"""Outil de calibration de l'environnement (Tâche 6).

Compare des politiques simples sur plusieurs niveaux de charge pour vérifier
que le problème est intéressant pour le RL :
  - aucune destination ne gagne partout ;
  - la meilleure destination dépend de la charge ;
  - il reste de la marge au-dessus de « glouton ».

Ces politiques servent uniquement à calibrer. Les heuristiques officielles
du projet (tout_local, tout_cloud, aleatoire, glouton) sont celles de Personne 2.

Usage :  python -m scripts.calibrate
"""
from pathlib import Path

import numpy as np
import yaml

from env.environment import EdgeCloudEnvironment
from env.nodes import build_nodes
from env.task_generator import TaskGenerator

CONFIGS = Path(__file__).resolve().parent.parent / "configs"

def _load_scenarios() -> dict[str, float]:
    with (CONFIGS / "scenarios.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return {name: float(params["arrival_rate"]) for name, params in cfg["scenarios"].items()}


# tâches par seconde (source unique : configs/scenarios.yaml)
SCENARIOS = _load_scenarios()
POLICIES = ("tout_local", "tout_cloud", "aleatoire", "glouton", "anticipatif")
EVAL_SEEDS = tuple(range(100, 108))   # graines d'évaluation (différentes de l'entraînement)


def _candidates(env):
    return [env.local, min(env.edges, key=lambda n: n.current_load), env.cloud]


def choose(policy, env, rng):
    """Action (0=Local, 1=Edge, 2=Cloud) choisie par la politique pour la tâche courante."""
    task = env.current_task
    if policy == "tout_local":
        return 0
    if policy == "tout_cloud":
        return 2
    if policy == "aleatoire":
        return int(rng.integers(0, 3))
    scores = []
    for node in _candidates(env):
        delay = node.estimate_execution_time(task)
        if policy == "glouton":                    # minimise le délai immédiat
            scores.append(delay)
        elif policy == "anticipatif":              # tient compte de l'énergie, de l'échéance
            load_added = task.cpu_cycles / (node.cpu_capacity * node.load_window)
            late = 5.0 if delay > task.deadline else 0.0
            scores.append(delay + 0.1 * node.energy(task) + 3.0 * load_added + late)
        else:
            raise ValueError(f"Politique inconnue : {policy}")
    return int(np.argmin(scores))


def make_env(arrival_rate, num_tasks=200):
    env = EdgeCloudEnvironment(num_tasks=num_tasks)
    env.task_generator.params["arrival_rate"] = arrival_rate
    return env


def evaluate(policy, arrival_rate, seeds=EVAL_SEEDS, num_tasks=200):
    """Moyennes sur plusieurs graines : reward, délai (s), énergie (J), % échéances ratées."""
    rows, counts = [], np.zeros(3)
    for seed in seeds:
        env = make_env(arrival_rate, num_tasks)
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        total = np.zeros(4)
        done = False
        while not done:
            action = choose(policy, env, rng)
            _, reward, done, _, info = env.step(action)
            total += (reward, info["delay"], info["energy"], float(info["deadline_missed"]))
            counts[action] += 1
        rows.append(total / num_tasks)
    reward, delay, energy, missed = np.mean(rows, axis=0)
    return {"reward": reward, "delay": delay, "energy": energy,
            "missed": missed, "share": counts / counts.sum()}


def best_destination_shares(n_tasks=2000, seed=0):
    """Part des tâches pour lesquelles Local / Edge / Cloud est le plus rapide (nœuds au repos)."""
    nodes = build_nodes(str(CONFIGS / "nodes.yaml"))
    generator = TaskGenerator.from_yaml(str(CONFIGS / "tasks.yaml"))
    generator.set_seed(seed)
    wins = np.zeros(3)
    for task in generator.generate_batch(n_tasks):
        delays = [nodes["local"].estimate_execution_time(task),
                  nodes["edge"][0].estimate_execution_time(task),
                  nodes["cloud"].estimate_execution_time(task)]
        wins[int(np.argmin(delays))] += 1
    return wins / wins.sum()


def main():
    shares = best_destination_shares()
    print("Meilleure destination par tâche (nœuds au repos) : "
          f"Local {shares[0]:.0%} | Edge {shares[1]:.0%} | Cloud {shares[2]:.0%}\n")
    for name, rate in SCENARIOS.items():
        print(f"== {name} (arrival_rate={rate}) ==")
        print(f"{'politique':12s} {'reward':>8s} {'délai(s)':>9s} {'énergie(J)':>11s} "
              f"{'ratées':>7s}   L/E/C (%)")
        for policy in POLICIES:
            r = evaluate(policy, rate)
            s = np.round(r["share"] * 100).astype(int)
            print(f"{policy:12s} {r['reward']:8.2f} {r['delay']:9.2f} {r['energy']:11.2f} "
                  f"{r['missed']*100:6.1f}%   {s[0]}/{s[1]}/{s[2]}")
        print()


if __name__ == "__main__":
    main()