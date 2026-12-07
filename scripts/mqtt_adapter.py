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
import time
from datetime import datetime, timezone

import numpy as np

from env.environment import ACTIONS
from scripts.calibrate import SCENARIOS, make_env

# Les politiques officielles sont celles de P2 ; ici on réutilise celles de la calibration.
from scripts.calibrate import choose

TOPIC_TASKS = "d6/tasks/new"
TOPIC_DECISIONS = "d6/decisions"
TOPIC_RESULTS = "d6/results"
POLICIES = ("tout_local", "tout_cloud", "aleatoire", "glouton")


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
        self.client.connect(host, port, keepalive=60)
        self.client.loop_start()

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


def run(policy, scenario, num_tasks, seed, publisher, interval):
    env = make_env(SCENARIOS[scenario], num_tasks)
    env.scenario = scenario
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    clock = Clock()
    done = False
    while not done:
        task = env.current_task
        publisher.publish(TOPIC_TASKS, build_task_message(task, scenario, seed, clock.now()))

        action = choose(policy, env, rng)
        publisher.publish(TOPIC_DECISIONS,
                          build_decision_message(task, ACTIONS[action], policy, clock.now()))

        _, _, done, _, info = env.step(action)
        publisher.publish(TOPIC_RESULTS,
                          build_result_message(task, info, env._last_result, policy, clock.now()))
        if interval > 0:
            time.sleep(interval)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", choices=POLICIES, default="glouton")
    p.add_argument("--scenario", choices=tuple(SCENARIOS), default="charge_moyenne")
    p.add_argument("--tasks", type=int, default=200, help="nombre de tâches")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=1883)
    p.add_argument("--interval", type=float, default=0.02, help="pause entre deux tâches (s)")
    p.add_argument("--dry-run", action="store_true", help="affiche les messages sans les publier")
    args = p.parse_args()

    publisher = Publisher(args.host, args.port, args.dry_run)
    try:
        run(args.policy, args.scenario, args.tasks, args.seed, publisher, args.interval)
    finally:
        publisher.close()
    if not args.dry_run:
        print(f"{args.tasks} tâches publiées ({args.policy}, {args.scenario}, seed {args.seed}).")


if __name__ == "__main__":
    main()
