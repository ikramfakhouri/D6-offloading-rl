"""Tâche 8 : comparaison finale des 6 méthodes, test apparié contre le glouton, graphiques."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on enregistre seulement des images
import matplotlib.pyplot as plt
import numpy as np

from agents.heuristics import AnticipatifAgent
from agents.rl_agents import DQNAgent, PPOAgent
from evaluate import (
    COL_AGENT,
    COL_DEADLINE_MISS_RATE,
    COL_TOTAL_REWARD,
    build_default_agents,
    compare_agents,
    write_csv,
)

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

SCENARIOS = ["charge_moyenne", "charge_elevee", "charge_tres_elevee"]
DEFAULT_EVAL_SEEDS = list(range(100, 130))  # 30 seeds, disjointes de l'entraînement (1000)
NUM_TASKS = 200
REFERENCE = "glouton"
RL_AGENTS = ["DQN", "PPO"]
N_BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 0
SMOOTH_WINDOW = 20


def load_rl_agents(scenario: str) -> dict[str, Any]:
    """Recharge DQN et PPO entraînés pour ce scénario (sans réentraîner)."""
    dqn = DQNAgent(env=None)
    dqn.load_model(MODELS_DIR / f"dqn_{scenario}.zip")
    ppo = PPOAgent(env=None)
    ppo.load_model(MODELS_DIR / f"ppo_{scenario}.zip")
    return {"DQN": dqn, "PPO": ppo}


def values_by_seed(detailed_rows: list[dict[str, Any]], agent: str, column: str) -> dict[int, float]:
    """{seed: valeur} pour un agent et une métrique."""
    return {int(r["seed"]): float(r[column]) for r in detailed_rows if r[COL_AGENT] == agent}


def paired_stats(candidate: dict[int, float], reference: dict[int, float]) -> dict[str, float]:
    """Différence apparié (candidat - référence), seed par seed, avec IC 95 % bootstrap."""
    seeds = sorted(set(candidate) & set(reference))
    diffs = np.array([candidate[s] - reference[s] for s in seeds])
    rng = np.random.default_rng(BOOTSTRAP_SEED)  # graine fixe : résultat reproductible
    idx = rng.integers(0, len(diffs), size=(N_BOOTSTRAP, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    return {
        "n_seeds": len(diffs),
        "mean_diff": float(diffs.mean()),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
        "wins": int((diffs > 0).sum()),
        "losses": int((diffs < 0).sum()),
    }


def summarize(detailed_rows: list[dict[str, Any]], scenario: str) -> list[dict[str, Any]]:
    """Moyenne ± écart-type de la reward et du taux de deadlines ratées, par agent."""
    out = []
    for agent in sorted({r[COL_AGENT] for r in detailed_rows}):
        rew = np.array(list(values_by_seed(detailed_rows, agent, COL_TOTAL_REWARD).values()))
        miss = np.array(list(values_by_seed(detailed_rows, agent, COL_DEADLINE_MISS_RATE).values()))
        out.append({
            "scenario": scenario, "agent": agent, "n_seeds": len(rew),
            "reward_mean": float(rew.mean()), "reward_std": float(rew.std(ddof=1)),
            "miss_rate_mean": float(miss.mean()), "miss_rate_std": float(miss.std(ddof=1)),
        })
    return out


def plot_bars(summary: list[dict[str, Any]], out_path: Path) -> None:
    """Barres de reward moyenne par agent, une figure par scénario côte à côte."""
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(6 * len(SCENARIOS), 4.5), sharey=False)
    for ax, scenario in zip(np.atleast_1d(axes), SCENARIOS):
        rows = [r for r in summary if r["scenario"] == scenario]
        rows.sort(key=lambda r: r["reward_mean"])
        ax.bar([r["agent"] for r in rows], [r["reward_mean"] for r in rows],
               yerr=[r["reward_std"] for r in rows], capsize=4)
        ax.set_title(scenario)
        ax.set_ylabel("Reward cumulée (plus haut = mieux)")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def read_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Lit (timesteps, episode_reward) d'un CSV de courbe d'apprentissage."""
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return (np.array([float(r["timesteps"]) for r in rows]),
            np.array([float(r["episode_reward"]) for r in rows]))


def plot_learning_curves(out_path: Path) -> None:
    """Courbes d'apprentissage lissées (moyenne glissante) de DQN et PPO."""
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(6 * len(SCENARIOS), 4.5))
    for ax, scenario in zip(np.atleast_1d(axes), SCENARIOS):
        for algo in ("dqn", "ppo"):
            path = RESULTS_DIR / f"learning_curve_{algo}_{scenario}.csv"
            if not path.exists():
                continue
            x, y = read_curve(path)
            k = min(SMOOTH_WINDOW, len(y))
            ax.plot(x[k - 1:], np.convolve(y, np.ones(k) / k, mode="valid"), label=algo.upper())
        ax.set_title(scenario)
        ax.set_xlabel("Timesteps d'entraînement")
        ax.set_ylabel(f"Reward par épisode (moyenne glissante {SMOOTH_WINDOW})")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Comparaison finale des 6 méthodes.")
    parser.add_argument("--seeds", type=int, default=len(DEFAULT_EVAL_SEEDS),
                        help="Nombre de seeds d'évaluation (à partir de 100).")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR,
                        help="Dossier de sortie des CSV et graphiques (défaut : results/).")
    parser.add_argument("--with-anticipatif", action="store_true",
                        help="Ajoute AnticipatifAgent et le test apparié contre lui.")
    parser.add_argument("--scenarios", nargs="+", default=None,
                        help="Scénarios à comparer (défaut : charge_moyenne, charge_elevee).")
    args = parser.parse_args()
    scenarios = list(args.scenarios) if args.scenarios else list(SCENARIOS)
    eval_seeds = list(range(100, 100 + args.seeds))
    output_dir: Path = args.output_dir

    output_dir.mkdir(parents=True, exist_ok=True)
    all_summary: list[dict[str, Any]] = []
    all_paired: list[dict[str, Any]] = []
    all_detail: list[dict[str, Any]] = []

    for scenario in scenarios:
        agents = {**build_default_agents(), **load_rl_agents(scenario)}  # agents neufs par scénario
        if args.with_anticipatif:
            ant = AnticipatifAgent()
            agents[ant.strategy_name] = ant
        detailed_rows, _ = compare_agents(
            agents=agents, scenario_name=scenario, seeds=eval_seeds, num_tasks=NUM_TASKS)
        all_detail.extend(detailed_rows)
        all_summary.extend(summarize(detailed_rows, scenario))

        # Test apparié : chaque méthode contre chaque heuristique (le critère du sujet)
        heuristics = [a for a in agents if a not in RL_AGENTS]
        for rl in RL_AGENTS:
            for heur in heuristics:
                rew = paired_stats(values_by_seed(detailed_rows, rl, COL_TOTAL_REWARD),
                                   values_by_seed(detailed_rows, heur, COL_TOTAL_REWARD))
                miss = paired_stats(values_by_seed(detailed_rows, rl, COL_DEADLINE_MISS_RATE),
                                    values_by_seed(detailed_rows, heur, COL_DEADLINE_MISS_RATE))
                all_paired.append({
                    "scenario": scenario, "agent": rl, "versus": heur,
                    "n_seeds": rew["n_seeds"],
                    "reward_diff_mean": rew["mean_diff"],
                    "reward_diff_ci_low": rew["ci_low"], "reward_diff_ci_high": rew["ci_high"],
                    "seeds_won": rew["wins"], "seeds_lost": rew["losses"],
                    "miss_diff_mean": miss["mean_diff"],
                    "significantly_better": rew["ci_low"] > 0,
                })

    suffix = "_lien" if all(s.endswith("_lien") for s in scenarios) else ""
    write_csv(all_detail, output_dir / f"final_detail{suffix}.csv")
    write_csv(all_summary, output_dir / f"final_summary{suffix}.csv")
    write_csv(all_paired, output_dir / f"final_paired{suffix}.csv")
    plot_bars(all_summary, output_dir / f"final_bars{suffix}.png")
    plot_learning_curves(output_dir / f"final_learning_curves{suffix}.png")

    print(f"\n=== Comparaison finale ({len(eval_seeds)} seeds : {eval_seeds[0]} à {eval_seeds[-1]}) ===")
    for scenario in scenarios:
        print(f"\n--- {scenario} ---")
        print(f"{'Agent':12s} {'Reward (moy ± std)':>24s} {'Deadlines ratées':>20s}")
        for r in sorted((r for r in all_summary if r["scenario"] == scenario),
                        key=lambda r: -r["reward_mean"]):
            print(f"{r['agent']:12s} {r['reward_mean']:>14.1f} ± {r['reward_std']:<7.1f} "
                  f"{r['miss_rate_mean'] * 100:>9.1f} % ± {r['miss_rate_std'] * 100:.1f}")
        print("\nTest apparié contre glouton (différence de reward, IC 95 %) :")
        for p in (p for p in all_paired if p["scenario"] == scenario and p["versus"] == REFERENCE):
            verdict = "MEILLEUR (significatif)" if p["significantly_better"] else "non prouvé"
            print(f"  {p['agent']}: {p['reward_diff_mean']:+.1f} "
                  f"[{p['reward_diff_ci_low']:+.1f} ; {p['reward_diff_ci_high']:+.1f}] "
                  f"| seeds gagnées {p['seeds_won']}/{p['n_seeds']} -> {verdict}")


if __name__ == "__main__":
    main()