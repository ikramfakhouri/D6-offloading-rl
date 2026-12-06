"""Banc d'évaluation unifié pour les agents heuristiques et RL."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from agents.heuristics import AllCloudAgent, AllLocalAgent, RandomAgent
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
RESULTS_DIR = Path(__file__).resolve().parent / "results"


class AgentProtocol(Protocol):
    """Interface minimale commune à tous les agents évalués."""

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


def evaluate_agent(
    agent: AgentProtocol,
    agent_name: str,
    scenario_name: str,
    seeds: list[int] | tuple[int, ...],
    tasks_path: str | Path | None = None,
    num_tasks: int = DEFAULT_NUM_TASKS,
    nodes_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Évalue un agent sur plusieurs seeds dans des environnements indépendants."""
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        env = EdgeCloudEnvironment(
            num_tasks=num_tasks,
            random_seed=seed,
            nodes_path=nodes_path,
            tasks_path=tasks_path,
        )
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
            f"{'Agent':<12} | {'Scénario':<10} | {'Delay (s)':<17} | "
            f"{'Energy moy (J)':<17} | {'Miss rate':<15} | "
            f"{'Reward cum.':<19} | {'L/E/C (%)'}"
        ),
        "-" * 116,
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
            f"{row[COL_AGENT]:<12} | {row[COL_SCENARIO]:<10} | {delay_str:<17} | "
            f"{energy_str:<17} | {miss_str:<15} | {reward_str:<19} | {lec_str}"
        )
    return "\n".join(lines)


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
        help="Nom du scénario évalué.",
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
    """Compare AllLocalAgent, AllCloudAgent et RandomAgent puis exporte les CSV."""
    args = parse_args()
    local_agent = AllLocalAgent()
    cloud_agent = AllCloudAgent()
    random_agent = RandomAgent(seed=DEFAULT_RANDOM_SEED)

    agents = {
        local_agent.strategy_name: local_agent,
        cloud_agent.strategy_name: cloud_agent,
        random_agent.strategy_name: random_agent,
    }
    detailed_rows, summary_rows = compare_agents(
        agents=agents,
        scenario_name=args.scenario,
        seeds=DEFAULT_SEEDS,
        tasks_path=args.tasks_path,
        num_tasks=args.num_tasks,
    )
    detail_path, summary_path = export_results(
        detailed_rows=detailed_rows,
        summary_rows=summary_rows,
        scenario_name=args.scenario,
        output_dir=args.output_dir,
    )
    print(format_summary_table(summary_rows))
    print(f"\nExport détail : {detail_path}")
    print(f"Export résumé : {summary_path}")


if __name__ == "__main__":
    main()
