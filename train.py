"""Script d'entraînement DQN / PPO par scénario et d'évaluation face aux heuristiques."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from agents.rl_agents import DQNAgent, PPOAgent
from evaluate import (
    COL_AGENT,
    COL_DEADLINE_MISS_RATE,
    COL_TOTAL_REWARD,
    SCENARIOS,
    build_default_agents,
    compare_agents,
    create_env,
    export_results,
    format_summary_table,
    resolve_arrival_rate,
    write_csv,
)

ROOT_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = ROOT_DIR / "configs"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

GLOUTON_AGENT_NAME = "glouton"
ALL_SCENARIOS = "tous"
ALGOS = {"dqn": "DQN", "ppo": "PPO"}

COL_EPISODE = "episode"
COL_TIMESTEPS = "timesteps"
COL_EPISODE_REWARD = "episode_reward"
COL_EPISODE_LENGTH = "episode_length"


class EpisodeRewardCallback(BaseCallback):
    """Enregistre la récompense et la longueur de chaque épisode terminé."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[dict[str, int | float]] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            ep_info = info.get("episode")
            if ep_info is not None:
                self.rows.append(
                    {
                        COL_EPISODE: len(self.rows) + 1,
                        COL_TIMESTEPS: int(self.num_timesteps),
                        COL_EPISODE_REWARD: float(ep_info["r"]),
                        COL_EPISODE_LENGTH: int(ep_info["l"]),
                    }
                )
        return True


def set_global_seeds(seed: int) -> None:
    """Fixe les graines Python, NumPy et PyTorch pour la reproductibilité."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path) -> dict[str, Any]:
    """Charge la configuration YAML d'entraînement."""
    with Path(path).open("r", encoding="utf-8") as f:
        return dict(yaml.safe_load(f))


def resolve_training_scenarios(
    cli_scenarios: list[str] | None,
    config_scenarios: list[str],
) -> list[str]:
    """Détermine et valide la liste des scénarios à entraîner."""
    chosen = list(cli_scenarios) if cli_scenarios else list(config_scenarios)
    if chosen == [ALL_SCENARIOS]:
        return list(SCENARIOS.keys())
    if ALL_SCENARIOS in chosen:
        raise ValueError("Utilisez '--scenarios tous' seul pour lancer tous les scénarios.")
    for name in chosen:
        resolve_arrival_rate(name)
    return chosen


def _find_summary_row(summary_rows: list[dict[str, Any]], agent_name: str) -> dict[str, Any]:
    """Retourne la ligne de résumé correspondant à `agent_name`."""
    for row in summary_rows:
        if row[COL_AGENT] == agent_name:
            return row
    raise KeyError(f"Agent introuvable dans le résumé : {agent_name!r}")


def build_agent(algo: str, env: Any, seed: int, config: dict[str, Any]):
    """Construit l'agent DQN ou PPO à partir de la config YAML."""
    if algo == "dqn":
        return DQNAgent(
            env=env,
            seed=seed,
            learning_rate=float(config["learning_rate"]),
            buffer_size=int(config["buffer_size"]),
            learning_starts=int(config["learning_starts"]),
            batch_size=int(config["batch_size"]),
            gamma=float(config["gamma"]),
            train_freq=int(config["train_freq"]),
            target_update_interval=int(config["target_update_interval"]),
            exploration_fraction=float(config["exploration_fraction"]),
            exploration_final_eps=float(config["exploration_final_eps"]),
        )
    return PPOAgent(
        env=env,
        seed=seed,
        learning_rate=float(config["learning_rate"]),
        n_steps=int(config["n_steps"]),
        batch_size=int(config["batch_size"]),
        n_epochs=int(config["n_epochs"]),
        gamma=float(config["gamma"]),
        gae_lambda=float(config["gae_lambda"]),
        clip_range=float(config["clip_range"]),
        ent_coef=float(config["ent_coef"]),
    )


def train_scenario(
    scenario_name: str,
    config: dict[str, Any],
    timesteps_override: int | None = None,
    algo: str = "dqn",
    tag: str = "",
) -> dict[str, Any]:
    """Entraîne un agent (DQN ou PPO) sur un scénario et le compare aux heuristiques."""
    seed = int(config["seed"])
    num_tasks = int(config["num_tasks"])
    timesteps = int(timesteps_override if timesteps_override is not None else config["timesteps"])
    eval_seeds = [int(s) for s in config["eval_seeds"]]
    agent_name = ALGOS[algo]
    suffix = f"_{tag}" if tag else ""

    set_global_seeds(seed)
    raw_env = create_env(scenario_name=scenario_name, num_tasks=num_tasks, random_seed=seed)
    raw_env.action_space.seed(seed)
    raw_env.observation_space.seed(seed)
    train_env = Monitor(raw_env)
    train_env.reset(seed=seed)

    agent = build_agent(algo, train_env, seed, config)

    callback = EpisodeRewardCallback()
    agent.train(timesteps=timesteps, callback=callback)

    curve_path = RESULTS_DIR / f"learning_curve_{algo}_{scenario_name}{suffix}.csv"
    write_csv(callback.rows, curve_path)

    model_path = MODELS_DIR / f"{algo}_{scenario_name}{suffix}.zip"
    agent.save_model(model_path)

    agents = {**build_default_agents(), agent_name: agent}
    detailed_rows, summary_rows = compare_agents(
        agents=agents,
        scenario_name=scenario_name,
        seeds=eval_seeds,
        num_tasks=num_tasks,
    )
    export_name = (scenario_name if algo == "dqn" else f"{scenario_name}_{algo}") + suffix
    detail_path, summary_path = export_results(
        detailed_rows=detailed_rows,
        summary_rows=summary_rows,
        scenario_name=export_name,
        output_dir=RESULTS_DIR,
    )

    print(f"\n=== {agent_name} | Scénario : {scenario_name} "
          f"({timesteps} timesteps, seed={seed}) ===")
    print(format_summary_table(summary_rows))
    print(f"Courbe d'apprentissage : {curve_path}")
    print(f"Modèle sauvegardé : {model_path}")
    print(f"Export détail : {detail_path}")
    print(f"Export résumé : {summary_path}")

    agent_row = _find_summary_row(summary_rows, agent_name)
    glouton_row = _find_summary_row(summary_rows, GLOUTON_AGENT_NAME)
    agent_rew = float(agent_row[f"{COL_TOTAL_REWARD}_mean"])
    glo_rew = float(glouton_row[f"{COL_TOTAL_REWARD}_mean"])
    agent_miss = float(agent_row[f"{COL_DEADLINE_MISS_RATE}_mean"])
    glo_miss = float(glouton_row[f"{COL_DEADLINE_MISS_RATE}_mean"])
    beats_glouton = (agent_rew > glo_rew) and (agent_miss < glo_miss)
    verdict = "oui" if beats_glouton else "non"
    print(
        f"{agent_name} bat-il glouton ({scenario_name}) ? {verdict} | "
        f"reward_cum: {agent_name}={agent_rew:.2f} vs glouton={glo_rew:.2f} | "
        f"miss_rate: {agent_name}={agent_miss:.3f} vs glouton={glo_miss:.3f}"
    )

    return {
        "scenario": scenario_name,
        "curve_path": curve_path,
        "model_path": model_path,
        "detail_path": detail_path,
        "summary_path": summary_path,
        "beats_glouton": beats_glouton,
    }


def parse_args() -> argparse.Namespace:
    """Analyse les arguments CLI de l'entraînement."""
    parser = argparse.ArgumentParser(description="Entraînement DQN/PPO pour le déchargement D6.")
    parser.add_argument(
        "--algo",
        choices=list(ALGOS),
        default="dqn",
        help="Algorithme à entraîner : dqn ou ppo.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML d'hyperparamètres (défaut : configs/<algo>.yaml).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Scénarios à entraîner (remplace le YAML ; accepte 'tous').",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Nombre de timesteps d'entraînement (remplace le YAML).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed d'entraînement (remplace le YAML).",
    )    
    return parser.parse_args()


def main() -> None:
    """Point d'entrée : entraîne et évalue l'algo choisi sur chaque scénario."""
    args = parse_args()
    config_path = args.config or str(CONFIGS_DIR / f"{args.algo}.yaml")
    config = load_config(config_path)
    tag = ""
    if args.seed is not None:
        config["seed"] = args.seed
        tag = f"s{args.seed}"
    scenarios = resolve_training_scenarios(args.scenarios, config["scenarios"])
    for scenario_name in scenarios:
        train_scenario(
            scenario_name=scenario_name,
            config=config,
            timesteps_override=args.timesteps,
            algo=args.algo,
            tag=tag,
        )


if __name__ == "__main__":
    main()