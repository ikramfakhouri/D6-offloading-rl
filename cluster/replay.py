"""Rejeu d'un épisode sur le cluster k3d (ou en --dry-run sans Docker).

Limite connue : le nœud local est émulé par une simple attente ``cycles / capacité``
(sans contention réelle sur l'appareil), et la latence réseau est mesurée depuis
le conteneur ``d6-device`` avec ``tc netem``.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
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
from env.experiment_config import ExperimentConfig
from env.reward import RewardCalculator
from scripts.mqtt_adapter import build_task_message
from service.decision_service import DecisionService

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT_DIR / "results" / "audit"
DEFAULT_REWARD_PATH = ROOT_DIR / "configs" / "reward.yaml"
DEST_TO_ACTION = {label: code for code, label in ACTIONS.items()}
BASE_UTC = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)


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


def _send_to_cluster(ip: str, size_mbit: float, cycles: float) -> float:
    """Envoie une tâche depuis d6-device vers `ip:8080` et renvoie le délai mesuré (s)."""
    bytes_count = int(size_mbit * 125000)
    cmd = (
        f"head -c {bytes_count} /dev/zero | curl -s -o /dev/null -w '%{{time_total}}' "
        f"-X POST -H 'Expect:' -H 'Content-Type: application/octet-stream' "
        f"--data-binary @- 'http://{ip}:8080/task?cycles={cycles}'"
    )
    out = subprocess.check_output(["docker", "exec", "d6-device", "sh", "-c", cmd], text=True)
    return float(out.strip())


def replay_episode(
    policy: str,
    scenario: str,
    seed: int,
    num_tasks: int | None = None,
    model_path: Path | None = None,
    time_scale: float = 1.0,
    dry_run: bool = False,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Rejoue un épisode complet et écrit ``replay_<policy>_<scenario>_<seed>.csv``."""
    cfg = ExperimentConfig.from_yaml(scenario)
    env = cfg.make_env(random_seed=seed)
    if num_tasks is not None:
        env.num_tasks = num_tasks
    obs, _ = env.reset(seed=seed)

    agent, is_service = _build_policy(policy, model_path, seed, env)
    reward_calc = RewardCalculator.from_yaml(DEFAULT_REWARD_PATH)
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

    rows: list[dict[str, Any]] = []
    prev_creation = 0.0
    done = False
    try:
        while not done:
            task = env.current_task
            gap = max(0.0, task.creation_time - prev_creation)
            prev_creation = task.creation_time
            if not dry_run and gap > 0 and time_scale > 0:
                time.sleep(gap / time_scale)

            if is_service:
                ts = (BASE_UTC + timedelta(seconds=task.creation_time)).isoformat().replace("+00:00", "Z")
                msg = build_task_message(task, scenario, seed, ts)
                decision = agent.decide(msg)
                action = DEST_TO_ACTION[decision["cible"]]
            else:
                action = agent.select_action(obs)

            obs, sim_reward, done, _, info = env.step(action)
            sim_delay = float(info["delay"])
            sim_energy = float(info["energy"])
            node_id = int(info["node_id"])

            if dry_run:
                real_delay = sim_delay
                wait_time_s = 0.0
                compute_time_s = sim_delay
                transfer_time_s = 0.0
            elif action == 0:
                rec = local_queue.submit(cycles=task.cpu_cycles, task_id=f"t-{info['task_id']}")
                wait_time_s = rec.wait_time_s * max(time_scale, 1.0)
                compute_time_s = rec.compute_time_s * max(time_scale, 1.0)
                transfer_time_s = 0.0
                real_delay = wait_time_s + compute_time_s
            else:
                real_delay = _send_to_cluster(ips[node_id], task.data_size, task.cpu_cycles)
                wait_time_s = 0.0
                compute_time_s = real_delay
                transfer_time_s = 0.0

            real_result = Result(
                node_id=node_id,
                node_type=NodeType(action),
                delay=real_delay,
                compute_time=compute_time_s,
                transfer_time=transfer_time_s,
                energy=sim_energy,
                deadline_missed=real_delay > task.deadline,
            )
            real_reward = reward_calc.reward(real_result, task)

            rows.append(
                {
                    "task_id": int(info["task_id"]),
                    "cible": str(info["destination"]),
                    "node_id": node_id,
                    "sim_delay_s": sim_delay,
                    "real_delay_s": real_delay,
                    "wait_time_s": wait_time_s,
                    "compute_time_s": compute_time_s,
                    "transfer_time_s": transfer_time_s,
                    "sim_energy_j": sim_energy,
                    "real_energy_j": sim_energy,
                    "energy_source": "estimated_p1",
                    "sim_deadline_missed": bool(info["deadline_missed"]),
                    "real_deadline_missed": bool(real_result.deadline_missed),
                    "sim_reward": float(sim_reward),
                    "real_reward": float(real_reward),
                }
            )
    finally:
        local_queue.close()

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
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_path = replay_episode(
        policy=args.policy,
        scenario=args.scenario,
        seed=args.seed,
        num_tasks=args.num_tasks,
        model_path=args.model_path,
        time_scale=args.time_scale,
        dry_run=args.dry_run,
        output_dir=args.output_dir,
    )
    print(f"Replay écrit : {out_path}")


if __name__ == "__main__":
    main()
