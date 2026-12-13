"""Rejeu d'un épisode sur le cluster k3d (boucle ouverte par défaut, ou --dry-run).

Limite connue : le nœud local est émulé par une file ``NodeQueue`` locale
(``cycles / capacité``), et la latence réseau est mesurée depuis ``d6-device``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import logging
import math
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agents.heuristics import (
    AllCloudAgent,
    AllLocalAgent,
    AnticipatifAgent,
    GreedyAgent,
    RandomAgent,
)
from cluster.node_worker import NodeQueue
from env.common import NodeType, Result
from env.environment import ACTIONS
from env.reward import RewardCalculator
from evaluate import CONTENTION_SCENARIOS, DEFAULT_NUM_TASKS, create_env, resolve_arrival_rate
from scripts.mqtt_adapter import build_task_message
from service.decision_service import DecisionService

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT_DIR / "results" / "audit"
DEFAULT_REWARD_PATH = ROOT_DIR / "configs" / "reward.yaml"
DEST_TO_ACTION = {label: code for code, label in ACTIONS.items()}
BASE_UTC = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)
DEFAULT_MAX_WORKERS = 64
SEND_LAG_WARN_S = 0.010

logger = logging.getLogger("d6.replay")


def _build_policy(
    policy: str,
    model_path: Path | None,
    seed: int,
    env: Any,
) -> tuple[Any, bool]:
    """Construit l'agent demandé et indique s'il s'agit d'un DecisionService."""
    if policy in ("DQN", "PPO"):
        if model_path is None:
            raise ValueError(f"--model-path est requis pour la politique {policy}.")
        return DecisionService(model_path=model_path, agent_type=policy), True
    mapping = {
        "tout_local": AllLocalAgent(),
        "tout_cloud": AllCloudAgent(),
        "aleatoire": RandomAgent(seed=seed),
        "glouton": GreedyAgent(),
        "anticipatif": AnticipatifAgent(),
    }
    if policy not in mapping:
        raise ValueError(f"Politique inconnue : {policy!r}")
    agent = mapping[policy]
    bind_fn = getattr(agent, "bind_env", None)
    if callable(bind_fn):
        bind_fn(env)
    return agent, False


def _container_ip(container: str, network: str = "k3d-d6") -> str:
    """Récupère l'IP d'un conteneur k3d sur le réseau Docker."""
    out = subprocess.check_output(
        ["docker", "inspect", "-f", f'{{{{(index .NetworkSettings.Networks "{network}").IPAddress}}}}', container],
        text=True,
    )
    return out.strip()


def _send_to_cluster(
    ip: str,
    size_mbit: float,
    cycles: float,
    task_id: str = "task",
) -> tuple[float, dict[str, Any] | None]:
    """Envoie une tâche depuis d6-device et renvoie ``(time_total_s, json_worker)``."""
    bytes_count = int(size_mbit * 125000)
    cmd = (
        f"head -c {bytes_count} /dev/zero | curl -s -w '\\n%{{time_total}}' "
        f"-X POST -H 'Expect:' -H 'Content-Type: application/octet-stream' "
        f"--data-binary @- 'http://{ip}:8080/task?cycles={cycles}&task_id={task_id}'"
    )
    out = subprocess.check_output(["docker", "exec", "d6-device", "sh", "-c", cmd], text=True).strip()
    lines = out.splitlines()
    time_total = float(lines[-1])
    body_str = "\n".join(lines[:-1]).strip()
    body = None
    if body_str.startswith("{"):
        try:
            body = json.loads(body_str)
        except json.JSONDecodeError:
            body = None
    return time_total, body


def _parse_cluster_response(
    res: float | tuple[float, dict[str, Any] | None],
) -> tuple[float, float, float, float]:
    """Extrait (real_delay, wait_s, compute_s, transfer_s) ; NaN si non mesurable."""
    if isinstance(res, tuple):
        real_delay, body = res
    else:
        real_delay, body = float(res), None

    if isinstance(body, dict) and "wait_ms" in body and "compute_ms" in body:
        wait_s = float(body["wait_ms"]) / 1000.0
        compute_s = float(body["compute_ms"]) / 1000.0
        server_s = float(body.get("server_ms", body["wait_ms"] + body["compute_ms"])) / 1000.0
        transfer_s = max(0.0, real_delay - server_s)
        return real_delay, wait_s, compute_s, transfer_s

    # Ancien worker ou mock sans détail JSON : impossible de séparer wait/compute/transfer
    return real_delay, math.nan, math.nan, math.nan


def replay_episode(
    policy: str,
    scenario: str,
    seed: int,
    num_tasks: int | None = None,
    model_path: Path | None = None,
    time_scale: float = 1.0,
    dry_run: bool = False,
    open_loop: bool = True,
    max_workers: int = DEFAULT_MAX_WORKERS,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Rejoue un épisode complet et écrit ``replay_<policy>_<scenario>_<seed>.csv``."""
    resolve_arrival_rate(scenario)
    env_kind = "contention" if scenario.endswith("_lien") or scenario in CONTENTION_SCENARIOS else "base"
    env = create_env(
        scenario_name=scenario,
        num_tasks=num_tasks if num_tasks is not None else DEFAULT_NUM_TASKS,
        random_seed=seed,
        env_kind=env_kind,
    )
    obs, _ = env.reset(seed=seed)

    agent, is_service = _build_policy(policy, model_path, seed, env)
    reward_calc = RewardCalculator.from_yaml(DEFAULT_REWARD_PATH)

    # 1. Planification déterministe des décisions dans l'ordre des tâches
    plan: list[dict[str, Any]] = []
    done = False
    while not done:
        task = env.current_task
        if is_service:
            ts = (BASE_UTC + timedelta(seconds=task.creation_time)).isoformat().replace("+00:00", "Z")
            msg = build_task_message(task, scenario, seed, ts)
            decision = agent.decide(msg)
            action = DEST_TO_ACTION[decision["cible"]]
        else:
            action = agent.select_action(obs)

        obs, sim_reward, done, _, info = env.step(action)
        plan.append(
            {
                "task": task,
                "task_id": int(info["task_id"]),
                "action": int(action),
                "destination": str(info["destination"]),
                "node_id": int(info["node_id"]),
                "sim_delay": float(info["delay"]),
                "sim_energy": float(info["energy"]),
                "sim_deadline_missed": bool(info["deadline_missed"]),
                "sim_reward": float(sim_reward),
            }
        )

    local_queue = NodeQueue(
        node_name="local-0",
        role="local",
        cpu_capacity=env.local.cpu_capacity,
        load_window=env.local.load_window,
        load_decay_rate=env.local.load_decay_rate,
        max_load=env.local.max_load,
        time_scale=time_scale,
        simulate_sleep=not dry_run,
    )

    ips: dict[int, str] = {}
    if not dry_run:
        ips = {
            1: _container_ip("k3d-d6-agent-0"),
            2: _container_ip("k3d-d6-agent-1"),
            3: _container_ip("k3d-d6-server-0"),
        }

    def _execute_item(item: dict[str, Any], send_lag_s: float) -> dict[str, Any]:
        task = item["task"]
        action = item["action"]
        node_id = item["node_id"]
        sim_delay = item["sim_delay"]
        sim_energy = item["sim_energy"]

        if dry_run:
            real_delay = sim_delay
            wait_s, compute_s, transfer_s = 0.0, sim_delay, 0.0
        elif action == 0:
            rec = local_queue.submit(cycles=task.cpu_cycles, task_id=f"t-{item['task_id']}")
            wait_s = rec.wait_time_s * max(time_scale, 1.0)
            compute_s = rec.compute_time_s * max(time_scale, 1.0)
            transfer_s = 0.0
            real_delay = wait_s + compute_s
        else:
            res = _send_to_cluster(ips[node_id], task.data_size, task.cpu_cycles, f"t-{item['task_id']}")
            real_delay, wait_s, compute_s, transfer_s = _parse_cluster_response(res)

        real_result = Result(
            node_id=node_id,
            node_type=NodeType(action),
            delay=real_delay,
            compute_time=compute_s if not math.isnan(compute_s) else real_delay,
            transfer_time=transfer_s if not math.isnan(transfer_s) else 0.0,
            energy=sim_energy,
            deadline_missed=real_delay > task.deadline,
        )
        real_reward = reward_calc.reward(real_result, task)
        return {
            "task_id": item["task_id"],
            "cible": item["destination"],
            "node_id": node_id,
            "sim_delay_s": sim_delay,
            "real_delay_s": real_delay,
            "wait_time_s": wait_s,
            "compute_time_s": compute_s,
            "transfer_time_s": transfer_s,
            "send_lag_s": send_lag_s,
            "sim_energy_j": sim_energy,
            "real_energy_j": sim_energy,
            "energy_source": "estimated_p1",
            "sim_deadline_missed": item["sim_deadline_missed"],
            "real_deadline_missed": bool(real_result.deadline_missed),
            "sim_reward": item["sim_reward"],
            "real_reward": float(real_reward),
        }

    rows: list[dict[str, Any]] = []
    try:
        if dry_run or not open_loop:
            prev_creation = 0.0
            for item in plan:
                gap = max(0.0, item["task"].creation_time - prev_creation)
                prev_creation = item["task"].creation_time
                if not dry_run and gap > 0 and time_scale > 0:
                    time.sleep(gap / time_scale)
                rows.append(_execute_item(item, send_lag_s=0.0))
        else:
            t0 = time.monotonic()
            scale = max(time_scale, 1e-6)
            in_flight_lock = threading.Lock()
            in_flight = 0
            warned_pool = False
            futures: list[concurrent.futures.Future[dict[str, Any]]] = []

            def _wrapped(it: dict[str, Any], lag: float) -> dict[str, Any]:
                nonlocal in_flight
                try:
                    return _execute_item(it, lag)
                finally:
                    with in_flight_lock:
                        in_flight -= 1

            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                for item in plan:
                    target_t = t0 + item["task"].creation_time / scale
                    sleep_s = target_t - time.monotonic()
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                    send_lag_s = max(0.0, time.monotonic() - target_t)

                    with in_flight_lock:
                        in_flight += 1
                        if in_flight >= max_workers and not warned_pool:
                            logger.warning(
                                "Nombre de requêtes simultanées (%d) >= taille du pool (%d).",
                                in_flight,
                                max_workers,
                            )
                            warned_pool = True

                    futures.append(pool.submit(_wrapped, item, send_lag_s))

                rows = [f.result() for f in futures]
    finally:
        local_queue.close()

    rows.sort(key=lambda r: r["task_id"])
    lags = [float(r["send_lag_s"]) for r in rows]
    max_lag = max(lags) if lags else 0.0
    mean_lag = sum(lags) / len(lags) if lags else 0.0
    print(f"send_lag_s : moyenne={mean_lag*1000:.2f} ms, max={max_lag*1000:.2f} ms")
    if mean_lag > SEND_LAG_WARN_S:
        logger.warning(
            "Retard d'envoi moyen élevé (%.2f ms > 10 ms) : le rejeu n'est plus fidèle.",
            mean_lag * 1000,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"replay_{policy}_{scenario}_{seed}.csv"
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rejeu d'un épisode sur le cluster k3d.")
    parser.add_argument("--policy", default="glouton")
    parser.add_argument("--scenario", default="charge_moyenne")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--num-tasks", type=int, default=None)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--open-loop", dest="open_loop", action="store_true", default=True)
    parser.add_argument("--closed-loop", dest="open_loop", action="store_false")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()
    out_path = replay_episode(
        policy=args.policy,
        scenario=args.scenario,
        seed=args.seed,
        num_tasks=args.num_tasks,
        model_path=args.model_path,
        time_scale=args.time_scale,
        dry_run=args.dry_run,
        open_loop=args.open_loop,
        max_workers=args.max_workers,
        output_dir=args.output_dir,
    )
    print(f"Replay écrit : {out_path}")


if __name__ == "__main__":
    main()
