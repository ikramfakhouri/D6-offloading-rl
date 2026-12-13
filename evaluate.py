"""Banc d'évaluation unifié pour les agents heuristiques et RL."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml

from agents.heuristics import AllCloudAgent, AllLocalAgent, GreedyAgent, RandomAgent
from env.environment import EdgeCloudEnvironment

# Clés attendues dans le dictionnaire `info` retourné par EdgeCloudEnvironment.step
INFO_TASK_ID = "task_id"
INFO_DESTINATION = "destination"
INFO_NODE_ID = "node_id"
INFO_DELAY = "delay"
INFO_ENERGY = "energy"
INFO_DEADLINE_MISSED = "deadline_missed"
INFO_REWARD = "reward"

# Noms de destinations retournés dans `info["destination"]`
DEST_LOCAL = "local"
DEST_EDGE = "edge"
DEST_CLOUD = "cloud"

# Noms des colonnes et métriques des résultats
COL_AGENT = "agent"
COL_SCENARIO = "scenario"
COL_SEED = "seed"
COL_NUM_TASKS = "num_tasks"
COL_NUM_SEEDS = "num_seeds"
COL_MEAN_DELAY = "mean_delay"
COL_MEAN_ENERGY = "mean_energy"
COL_TOTAL_ENERGY = "total_energy"
COL_DEADLINE_MISS_RATE = "deadline_miss_rate"
COL_TOTAL_REWARD = "total_reward"
COL_PCT_LOCAL = "pct_local"
COL_PCT_EDGE = "pct_edge"
COL_PCT_CLOUD = "pct_cloud"

SUMMARY_METRICS = (
    COL_MEAN_DELAY,
    COL_MEAN_ENERGY,
    COL_TOTAL_ENERGY,
    COL_DEADLINE_MISS_RATE,
    COL_TOTAL_REWARD,
    COL_PCT_LOCAL,
    COL_PCT_EDGE,
    COL_PCT_CLOUD,
)

DEFAULT_NUM_TASKS = 200
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_RANDOM_SEED = 123
DEFAULT_SCENARIO = "defaut"
ALL_SCENARIOS = "tous"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

SCENARIOS_PATH = Path(__file__).resolve().parent / "configs" / "scenarios.yaml"


def _load_scenarios(path: Path = SCENARIOS_PATH) -> dict[str, float]:
    """Charge les taux d'arrivée des scénarios depuis `configs/scenarios.yaml`."""
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return {name: float(params["arrival_rate"]) for name, params in cfg["scenarios"].items()}


# Taux d'arrivée (tâches/s) lus depuis configs/scenarios.yaml
SCENARIOS: dict[str, float] = _load_scenarios()
CONTENTION_SCENARIOS: dict[str, float] = {
    "charge_elevee_lien": SCENARIOS["charge_elevee"],
    "charge_tres_elevee_lien": SCENARIOS["charge_tres_elevee"],
}


class AgentProtocol(Protocol):
    """Interface minimale commune à tous les agents évalués.

    Un agent nécessitant un accès en lecture à l'environnement (ex. GreedyAgent)
    peut aussi définir une méthode optionnelle ``bind_env(env)``, appelée
    automatiquement après la création de chaque environnement.
    """

    def select_action(self, obs: object) -> int:
        """Choisit une action entière (0=local, 1=edge, 2=cloud)."""


def run_episode(
    agent: AgentProtocol,
    env: EdgeCloudEnvironment,
    seed: int,
) -> dict[str, int | float]:
    """Exécute un épisode complet pour un agent et retourne les métriques."""
    obs, _ = env.reset(seed=seed)
    terminated = False
    truncated = False

    task_count = 0
    total_delay = 0.0
    total_energy = 0.0
    total_reward = 0.0
    deadline_misses = 0
    dest_counts = {DEST_LOCAL: 0, DEST_EDGE: 0, DEST_CLOUD: 0}

    while not (terminated or truncated):
        action = agent.select_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)

        task_count += 1
        total_delay += float(info[INFO_DELAY])
        total_energy += float(info[INFO_ENERGY])
        total_reward += float(reward)
        if bool(info[INFO_DEADLINE_MISSED]):
            deadline_misses += 1

        destination = str(info[INFO_DESTINATION])
        if destination not in dest_counts:
            raise ValueError(f"Destination inconnue dans info : {destination!r}")
        dest_counts[destination] += 1

    if task_count == 0:
        raise ValueError("L'épisode s'est terminé sans aucune tâche traitée.")

    return {
        COL_SEED: int(seed),
        COL_NUM_TASKS: task_count,
        COL_MEAN_DELAY: total_delay / task_count,
        COL_MEAN_ENERGY: total_energy / task_count,
        COL_TOTAL_ENERGY: total_energy,
        COL_DEADLINE_MISS_RATE: deadline_misses / task_count,
        COL_TOTAL_REWARD: total_reward,
        COL_PCT_LOCAL: 100.0 * dest_counts[DEST_LOCAL] / task_count,
        COL_PCT_EDGE: 100.0 * dest_counts[DEST_EDGE] / task_count,
        COL_PCT_CLOUD: 100.0 * dest_counts[DEST_CLOUD] / task_count,
    }


def resolve_arrival_rate(scenario_name: str) -> float | None:
    """Retourne le taux d'arrivée associé à `scenario_name`, ou None pour `defaut`."""
    if scenario_name in SCENARIOS:
        return SCENARIOS[scenario_name]
    if scenario_name in CONTENTION_SCENARIOS:
        return CONTENTION_SCENARIOS[scenario_name]
    if scenario_name == DEFAULT_SCENARIO:
        return None
    valid = [DEFAULT_SCENARIO, *SCENARIOS.keys(), *CONTENTION_SCENARIOS.keys()]
    raise ValueError(f"Scénario inconnu : {scenario_name!r}. Choix possibles : {valid}.")


def create_env(
    scenario_name: str = DEFAULT_SCENARIO,
    num_tasks: int = DEFAULT_NUM_TASKS,
    random_seed: int = 0,
    nodes_path: str | Path | None = None,
    tasks_path: str | Path | None = None,
    env_kind: str = "base",
) -> EdgeCloudEnvironment:
    """Crée un EdgeCloudEnvironment (ou ContentionEnv) et applique l'arrival_rate."""
    arrival_rate = resolve_arrival_rate(scenario_name)
    use_contention = env_kind == "contention" or scenario_name in CONTENTION_SCENARIOS
    if use_contention:
        from contention.env import ContentionEnv

        env_cls = ContentionEnv
    else:
        env_cls = EdgeCloudEnvironment
    env = env_cls(
        num_tasks=num_tasks,
        random_seed=random_seed,
        nodes_path=nodes_path,
        tasks_path=tasks_path,
        scenario=scenario_name,
    )
    if arrival_rate is not None:
        env.task_generator.params["arrival_rate"] = arrival_rate
    return env


def evaluate_agent(
    agent: AgentProtocol,
    agent_name: str,
    scenario_name: str,
    seeds: list[int] | tuple[int, ...],
    tasks_path: str | Path | None = None,
    num_tasks: int = DEFAULT_NUM_TASKS,
    nodes_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Évalue un agent sur plusieurs seeds dans des environnements indépendants.

    Si l'agent expose ``bind_env(env)``, celle-ci est appelée avant chaque épisode.
    """
    resolve_arrival_rate(scenario_name)
    rows: list[dict[str, Any]] = []
    bind_env = getattr(agent, "bind_env", None)

    for seed in seeds:
        env = create_env(
            scenario_name=scenario_name,
            num_tasks=num_tasks,
            random_seed=seed,
            nodes_path=nodes_path,
            tasks_path=tasks_path,
        )
        if callable(bind_env):
            bind_env(env)
        episode_metrics = run_episode(agent, env, seed=seed)
        rows.append(
            {
                COL_AGENT: agent_name,
                COL_SCENARIO: scenario_name,
                **episode_metrics,
            }
        )
    return rows


def _summarize_group(
    agent_name: str,
    scenario_name: str,
    group_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Calcule la moyenne et l'écart-type (ddof=0) pour un couple (agent, scénario)."""
    summary: dict[str, Any] = {
        COL_AGENT: agent_name,
        COL_SCENARIO: scenario_name,
        COL_NUM_SEEDS: len(group_rows),
    }
    for metric in SUMMARY_METRICS:
        values = np.array([float(row[metric]) for row in group_rows], dtype=float)
        summary[f"{metric}_mean"] = float(np.mean(values))
        summary[f"{metric}_std"] = float(np.std(values, ddof=0))
    return summary


def compare_agents(
    agents: dict[str, AgentProtocol],
    scenario_name: str,
    seeds: list[int] | tuple[int, ...],
    tasks_path: str | Path | None = None,
    num_tasks: int = DEFAULT_NUM_TASKS,
    nodes_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare plusieurs agents sur un scénario et retourne (détail, résumé)."""
    detailed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for agent_name, agent in agents.items():
        agent_rows = evaluate_agent(
            agent=agent,
            agent_name=agent_name,
            scenario_name=scenario_name,
            seeds=seeds,
            tasks_path=tasks_path,
            num_tasks=num_tasks,
            nodes_path=nodes_path,
        )
        detailed_rows.extend(agent_rows)
        summary_rows.append(_summarize_group(agent_name, scenario_name, agent_rows))

    return detailed_rows, summary_rows


def _sanitize_filename(value: str) -> str:
    """Nettoie un nom de scénario pour l'utiliser dans un nom de fichier."""
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in value).strip("_") or "default"


def write_csv(rows: list[dict[str, Any]], file_path: Path) -> Path:
    """Écrit une liste de dictionnaires dans un fichier CSV UTF-8."""
    if not rows:
        raise ValueError("Impossible d'exporter un tableau vide vers CSV.")
    file_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with file_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return file_path


def export_results(
    detailed_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    scenario_name: str,
    output_dir: str | Path = RESULTS_DIR,
) -> tuple[Path, Path]:
    """Exporte les résultats détaillés et résumés vers `output_dir` en CSV."""
    target_dir = Path(output_dir)
    safe_scenario = _sanitize_filename(scenario_name)
    detail_path = target_dir / f"evaluation_detail_{safe_scenario}.csv"
    summary_path = target_dir / f"evaluation_summary_{safe_scenario}.csv"
    write_csv(detailed_rows, detail_path)
    write_csv(summary_rows, summary_path)
    return detail_path, summary_path


def format_summary_table(summary_rows: list[dict[str, Any]]) -> str:
    """Formate le tableau résumé en texte lisible (moyenne ± écart-type)."""
    lines = [
        (
            f"{'Agent':<12} | {'Scénario':<14} | {'Delay (s)':<17} | "
            f"{'Energy moy (J)':<17} | {'Miss rate':<15} | "
            f"{'Reward cum.':<19} | {'L/E/C (%)'}"
        ),
        "-" * 120,
    ]
    for row in summary_rows:
        delay_str = f"{row[f'{COL_MEAN_DELAY}_mean']:.3f} ± {row[f'{COL_MEAN_DELAY}_std']:.3f}"
        energy_str = f"{row[f'{COL_MEAN_ENERGY}_mean']:.3f} ± {row[f'{COL_MEAN_ENERGY}_std']:.3f}"
        miss_str = (
            f"{row[f'{COL_DEADLINE_MISS_RATE}_mean']:.3f} ± "
            f"{row[f'{COL_DEADLINE_MISS_RATE}_std']:.3f}"
        )
        reward_str = f"{row[f'{COL_TOTAL_REWARD}_mean']:.2f} ± {row[f'{COL_TOTAL_REWARD}_std']:.2f}"
        lec_str = (
            f"{row[f'{COL_PCT_LOCAL}_mean']:.1f}/"
            f"{row[f'{COL_PCT_EDGE}_mean']:.1f}/"
            f"{row[f'{COL_PCT_CLOUD}_mean']:.1f}"
        )
        lines.append(
            f"{row[COL_AGENT]:<12} | {row[COL_SCENARIO]:<14} | {delay_str:<17} | "
            f"{energy_str:<17} | {miss_str:<15} | {reward_str:<19} | {lec_str}"
        )
    return "\n".join(lines)


def resolve_scenarios(
    scenarios: list[str] | None,
    single_scenario: str = DEFAULT_SCENARIO,
) -> list[str]:
    """Résout la liste des scénarios CLI en gérant le mot-clé ``tous``."""
    if not scenarios:
        resolve_arrival_rate(single_scenario)
        return [single_scenario]
    if scenarios == [ALL_SCENARIOS]:
        return list(SCENARIOS.keys())
    if ALL_SCENARIOS in scenarios:
        raise ValueError("Utilisez '--scenarios tous' seul pour lancer tous les scénarios.")
    for name in scenarios:
        resolve_arrival_rate(name)
    return list(scenarios)


def build_default_agents() -> dict[str, AgentProtocol]:
    """Construit les 4 agents heuristiques de référence avec seed fixe."""
    agents_list = (
        AllLocalAgent(),
        AllCloudAgent(),
        RandomAgent(seed=DEFAULT_RANDOM_SEED),
        GreedyAgent(),
    )
    return {agent.strategy_name: agent for agent in agents_list}


def parse_args() -> argparse.Namespace:
    """Analyse les arguments CLI pour l'évaluation des heuristiques."""
    parser = argparse.ArgumentParser(description="Évaluation comparative des agents D6.")
    parser.add_argument(
        "--tasks-path",
        type=str,
        default=None,
        help="Chemin vers le fichier YAML des tâches (par défaut : configs/tasks.yaml).",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default=DEFAULT_SCENARIO,
        help="Nom d'un scénario unique (ignoré si --scenarios est fourni).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Un ou plusieurs scénarios (ou 'tous' pour charge_faible, charge_moyenne, charge_elevee).",
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=DEFAULT_NUM_TASKS,
        help="Nombre de tâches par épisode.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(RESULTS_DIR),
        help="Dossier de sortie des fichiers CSV.",
    )
    return parser.parse_args()


def main() -> None:
    """Compare les 4 heuristiques sur un ou plusieurs scénarios et exporte les CSV."""
    args = parse_args()
    scenario_names = resolve_scenarios(args.scenarios, args.scenario)

    for idx, scenario_name in enumerate(scenario_names):
        if idx > 0:
            print()
        agents = build_default_agents()
        detailed_rows, summary_rows = compare_agents(
            agents=agents,
            scenario_name=scenario_name,
            seeds=DEFAULT_SEEDS,
            tasks_path=args.tasks_path,
            num_tasks=args.num_tasks,
        )
        detail_path, summary_path = export_results(
            detailed_rows=detailed_rows,
            summary_rows=summary_rows,
            scenario_name=scenario_name,
            output_dir=args.output_dir,
        )
        print(f"=== Scénario : {scenario_name} ===")
        print(format_summary_table(summary_rows))
        print(f"Export détail : {detail_path}")
        print(f"Export résumé : {summary_path}")


if __name__ == "__main__":
    main()
