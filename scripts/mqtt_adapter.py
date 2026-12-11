"""Adaptateur MQTT : publie sur MQTT ce que fait l'environnement de P1.

Fait tourner EdgeCloudEnvironment avec une politique simple, et publie pour
chaque tâche trois messages, au format du contrat docs/interfaces.md (v0.2) :
    d6/tasks/new    la tâche à placer
    d6/decisions    la cible choisie (local, edge ou cloud)
    d6/results      le résultat (latence en ms, énergie en J, reward...)

Conversions : secondes -> millisecondes ; deadline_missed -> deadline_respectee.

Usage (depuis la racine du dépôt) :
    python -m scripts.mqtt_adapter --dry-run --tasks 3
    python -m scripts.mqtt_adapter --policy glouton --scenario charge_moyenne --tasks 200
"""
import argparse
import json
import os
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from env.environment import ACTIONS
from env.experiment_config import ExperimentConfig

# Les politiques officielles sont celles de P2 ; ici on réutilise celles de la calibration.
from scripts.calibrate import choose

TOPIC_TASKS = "d6/tasks/new"
TOPIC_DECISIONS = "d6/decisions"
TOPIC_RESULTS = "d6/results"
POLICIES = ("tout_local", "tout_cloud", "aleatoire", "glouton", "DQN", "PPO")
RL_POLICIES = ("DQN", "PPO")


class Clock:
    """Horodatages ISO 8601 UTC en millisecondes, strictement croissants.

    Deux points InfluxDB ayant les mêmes tags et le même horodatage s'écrasent :
    on garantit donc au moins 1 ms d'écart entre deux messages.
    """

    def __init__(self):
        self._last_ms = 0

    def now(self) -> str:
        ms = max(int(time.time() * 1000), self._last_ms + 1)
        self._last_ms = ms
        dt = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ms % 1000:03d}Z"


def task_id(numero: int) -> str:
    return f"t-{numero:06d}"


def build_task_message(task, scenario, seed, ts):
    return {
        "id": task_id(task.task_id),
        "timestamp": ts,
        "taille": round(task.data_size, 3),            # Mbit
        "complexite": round(task.cpu_cycles, 3),       # Gcycles
        "echeance": round(task.deadline * 1000, 1),    # s -> ms
        "priorite": int(task.priority),
        "scenario": scenario,
        "seed": seed,
        "creation_time": round(float(task.creation_time), 6),  # s simulées
    }


def build_decision_message(task, cible, agent, ts):
    return {"id": task_id(task.task_id), "timestamp": ts, "cible": cible, "agent": agent}


def build_result_message(task, info, last_result, agent, ts):
    return {
        "id": task_id(task.task_id),
        "timestamp": ts,
        "cible": info["destination"],
        "agent": agent,
        "scenario": info["scenario"],
        "latence": round(info["delay"] * 1000, 3),               # s -> ms
        "energie": round(info["energy"], 6),                     # J
        "deadline_respectee": not info["deadline_missed"],       # inversé
        "reward": round(info["reward"], 6),
        "seed": info["seed"],
        "noeud": info["node_id"],
        "temps_calcul": round(last_result.compute_time * 1000, 3),
        "temps_transfert": round(last_result.transfer_time * 1000, 3),
        "priorite": int(task.priority),
    }


ENV_FILE = Path(__file__).resolve().parent.parent / "infra" / ".env"


def mqtt_credentials(env_file=ENV_FILE):
    """Identifiants MQTT : variables d'environnement, sinon infra/.env."""
    values = {}
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.lstrip().startswith("#"):
                values[key.strip()] = value.strip().strip("\"'")
    values.update(os.environ)
    return values.get("MQTT_USER"), values.get("MQTT_PASSWORD")


class Publisher:
    def __init__(self, host, port, dry_run):
        self.dry_run = dry_run
        self.client = None
        self._last = None
        if dry_run:
            return
        import paho.mqtt.client as mqtt
        try:  # paho-mqtt >= 2
            self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        except AttributeError:  # paho-mqtt 1.x
            self.client = mqtt.Client()
        user, password = mqtt_credentials()
        if user:
            self.client.username_pw_set(user, password)
        answered, result = threading.Event(), []

        def on_connect(client, userdata, flags, reason, *args):
            result.append(reason)
            answered.set()

        self.client.on_connect = on_connect
        self.client.connect(host, port, keepalive=60)
        self.client.loop_start()
        # Sans ce contrôle, un mauvais mot de passe passerait inaperçu.
        if not answered.wait(10) or result[0] != 0:
            self.client.loop_stop()
            raise SystemExit(f"Connexion MQTT refusée ({result[0] if result else 'pas de réponse'}) : "
                             "vérifiez MQTT_USER et MQTT_PASSWORD dans infra/.env")

    def publish(self, topic, payload):
        if self.dry_run:
            print(f"{topic} {json.dumps(payload, ensure_ascii=False)}")
            return
        self._last = self.client.publish(topic, json.dumps(payload), qos=1)

    def close(self):
        if self.client is None:
            return
        if self._last is not None:
            self._last.wait_for_publish(timeout=10)
        self.client.loop_stop()
        self.client.disconnect()


def _build_rl_agent(policy: str, model_path: str | Path | None):
    if not model_path:
        raise ValueError(f"--model-path est requis pour la politique {policy}.")
    from agents.rl_agents import DQNAgent, PPOAgent

    cls = DQNAgent if policy == "DQN" else PPOAgent
    return cls(env=None).load_model(model_path)


def run(policy, scenario, num_tasks, seed, publisher, interval, model_path=None):
    config = ExperimentConfig.from_yaml(scenario)
    if num_tasks is not None:
        config = replace(config, num_tasks=num_tasks)
    env = config.make_env(random_seed=seed)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    rl_agent = _build_rl_agent(policy, model_path) if policy in RL_POLICIES else None
    clock = Clock()
    done = False
    while not done:
        task = env.current_task
        publisher.publish(TOPIC_TASKS, build_task_message(task, scenario, seed, clock.now()))

        action = rl_agent.select_action(obs) if rl_agent is not None else choose(policy, env, rng)
        publisher.publish(TOPIC_DECISIONS,
                          build_decision_message(task, ACTIONS[action], policy, clock.now()))

        obs, _, done, _, info = env.step(action)
        publisher.publish(TOPIC_RESULTS,
                          build_result_message(task, info, env._last_result, policy, clock.now()))
        if interval > 0:
            time.sleep(interval)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", choices=POLICIES, default="glouton")
    p.add_argument("--scenario", choices=ExperimentConfig.available(), default="charge_moyenne")
    p.add_argument("--tasks", type=int, help="nombre de tâches (défaut : configs/scenarios.yaml)")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=1883)
    p.add_argument("--interval", type=float, default=0.02, help="pause entre deux tâches (s)")
    p.add_argument("--model-path", default=None, help="chemin du modèle .zip pour DQN ou PPO")
    p.add_argument("--dry-run", action="store_true", help="affiche les messages sans les publier")
    args = p.parse_args()

    if args.tasks is None:
        args.tasks = ExperimentConfig.from_yaml(args.scenario).num_tasks

    publisher = Publisher(args.host, args.port, args.dry_run)
    try:
        run(args.policy, args.scenario, args.tasks, args.seed, publisher, args.interval, args.model_path)
    finally:
        publisher.close()
    if not args.dry_run:
        print(f"{args.tasks} tâches publiées ({args.policy}, {args.scenario}, seed {args.seed}).")


if __name__ == "__main__":
    main()
