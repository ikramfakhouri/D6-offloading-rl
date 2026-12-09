"""Entraînement multi-graines (2001..2005) pour DQN et PPO, avec agrégation contre glouton et anticipatif."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from agents.heuristics import AnticipatifAgent, GreedyAgent
from agents.rl_agents import DQNAgent, PPOAgent
from evaluate import (
    COL_AGENT,
    COL_DEADLINE_MISS_RATE,
    COL_TOTAL_REWARD,
    compare_agents,
    write_csv,
)
from train import CONFIGS_DIR, MODELS_DIR, load_config, train_scenario

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT_DIR / "results" / "audit"
DEFAULT_SEEDS = (2001, 2002, 2003, 2004, 2005)
DEFAULT_ALGOS = ("dqn", "ppo")
DEFAULT_SCENARIOS = ("charge_elevee", "charge_tres_elevee")
DEFAULT_EVAL_SEEDS = tuple(range(100, 130))


def _load_trained_agent(algo: str, model_path: Path):
    """Recharge un modèle DQN ou PPO sauvegardé sans relancer d'entraînement."""
    cls = DQNAgent if algo == "dqn" else PPOAgent
    return cls(env=None).load_model(model_path)


def _mean_metric(detailed_rows: list[dict[str, Any]], agent_name: str, column: str) -> float:
    """Calcule la moyenne d'une métrique sur les graines d'évaluation pour un agent."""
    vals = [float(r[column]) for r in detailed_rows if r[COL_AGENT] == agent_name]
    return float(np.mean(vals))


def summarize_multiseed(per_seed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Agrège moyenne ± écart-type ENTRE graines d'entraînement par (algo, scénario)."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in per_seed_rows:
        key = (str(row["algo"]), str(row["scenario"]))
        groups.setdefault(key, []).append(row)

    summary: list[dict[str, Any]] = []
    for (algo, scenario), rows in groups.items():
        ddof = 1 if len(rows) > 1 else 0
        rew = np.array([float(r["rl_reward"]) for r in rows], dtype=float)
        miss = np.array([float(r["rl_miss_rate"]) for r in rows], dtype=float)
        d_glo = np.array([float(r["diff_vs_glouton"]) for r in rows], dtype=float)
        d_ant = np.array([float(r["diff_vs_anticipatif"]) for r in rows], dtype=float)
        summary.append(
            {
                "algo": algo,
                "scenario": scenario,
                "n_train_seeds": len(rows),
                "reward_mean": float(rew.mean()),
                "reward_std": float(rew.std(ddof=ddof)),
                "miss_rate_mean": float(miss.mean()),
                "miss_rate_std": float(miss.std(ddof=ddof)),
                "diff_vs_glouton_mean": float(d_glo.mean()),
                "diff_vs_glouton_std": float(d_glo.std(ddof=ddof)),
                "diff_vs_anticipatif_mean": float(d_ant.mean()),
                "diff_vs_anticipatif_std": float(d_ant.std(ddof=ddof)),
            }
        )
    return summary


def run_multiseed(
    seeds: tuple[int, ...] | list[int] = DEFAULT_SEEDS,
    algos: tuple[str, ...] | list[str] = DEFAULT_ALGOS,
    scenarios: tuple[str, ...] | list[str] = DEFAULT_SCENARIOS,
    timesteps: int | None = None,
    eval_seeds: tuple[int, ...] | list[int] = DEFAULT_EVAL_SEEDS,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Entraîne chaque (algo, scénario, seed) avec tag s<seed> et agrège les résultats."""
    per_seed_rows: list[dict[str, Any]] = []
    baselines = {
        "glouton": GreedyAgent(),
        "anticipatif": AnticipatifAgent(),
    }

    for algo in algos:
        base_config = load_config(CONFIGS_DIR / f"{algo}.yaml")
        num_tasks = int(base_config["num_tasks"])
        for scenario in scenarios:
            for seed in seeds:
                cfg = dict(base_config)
                cfg["seed"] = int(seed)
                tag = f"s{seed}"
                train_res = train_scenario(
                    scenario_name=scenario,
                    config=cfg,
                    timesteps_override=timesteps,
                    algo=algo,
                    tag=tag,
                )
                model_path = Path(train_res["model_path"])
                rl_agent = _load_trained_agent(algo, model_path)
                rl_name = algo.upper()
                agents = {**baselines, rl_name: rl_agent}
                detailed, _ = compare_agents(
                    agents=agents,
                    scenario_name=scenario,
                    seeds=list(eval_seeds),
                    num_tasks=num_tasks,
                )
                rl_rew = _mean_metric(detailed, rl_name, COL_TOTAL_REWARD)
                rl_miss = _mean_metric(detailed, rl_name, COL_DEADLINE_MISS_RATE)
                glo_rew = _mean_metric(detailed, "glouton", COL_TOTAL_REWARD)
                ant_rew = _mean_metric(detailed, "anticipatif", COL_TOTAL_REWARD)
                per_seed_rows.append(
                    {
                        "algo": rl_name,
                        "scenario": scenario,
                        "train_seed": int(seed),
                        "model_path": str(model_path.relative_to(ROOT_DIR)),
                        "rl_reward": rl_rew,
                        "rl_miss_rate": rl_miss,
                        "glouton_reward": glo_rew,
                        "anticipatif_reward": ant_rew,
                        "diff_vs_glouton": rl_rew - glo_rew,
                        "diff_vs_anticipatif": rl_rew - ant_rew,
                    }
                )

    summary_rows = summarize_multiseed(per_seed_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(per_seed_rows, output_dir / "multiseed_detail.csv")
    write_csv(summary_rows, output_dir / "multiseed_summary.csv")
    return per_seed_rows, summary_rows


def parse_args() -> argparse.Namespace:
    """Analyse les arguments CLI de l'entraînement multi-graines."""
    parser = argparse.ArgumentParser(description="Entraînement multi-graines DQN/PPO (2001..2005).")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--algos", nargs="+", choices=["dqn", "ppo"], default=list(DEFAULT_ALGOS))
    parser.add_argument("--scenarios", nargs="+", default=list(DEFAULT_SCENARIOS))
    parser.add_argument("--timesteps", type=int, default=None,
                        help="Nombre de timesteps (défaut : valeur du YAML de chaque algo).")
    parser.add_argument("--eval-seeds-count", type=int, default=len(DEFAULT_EVAL_SEEDS),
                        help="Nombre de graines d'évaluation à partir de 100.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    """Point d'entrée CLI."""
    args = parse_args()
    eval_seeds = list(range(100, 100 + args.eval_seeds_count))
    _, summary_rows = run_multiseed(
        seeds=args.seeds,
        algos=args.algos,
        scenarios=args.scenarios,
        timesteps=args.timesteps,
        eval_seeds=eval_seeds,
        output_dir=args.output_dir,
    )
    print("\n=== Résumé multi-graines ===")
    for r in summary_rows:
        print(
            f"{r['algo']:4s} | {r['scenario']:18s} | "
            f"reward={r['reward_mean']:.1f} ± {r['reward_std']:.1f} | "
            f"miss={r['miss_rate_mean']*100:.1f}% ± {r['miss_rate_std']*100:.1f}% | "
            f"vs glouton={r['diff_vs_glouton_mean']:+.1f} | "
            f"vs anticipatif={r['diff_vs_anticipatif_mean']:+.1f}"
        )


if __name__ == "__main__":
    main()
