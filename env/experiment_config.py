"""Scénarios d'expérience reproductibles (package Config)."""
from dataclasses import dataclass
from pathlib import Path

import yaml

from env.environment import EdgeCloudEnvironment

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "configs" / "scenarios.yaml"


@dataclass(frozen=True)
class ExperimentConfig:
    scenario_name: str
    arrival_rate: float            # tâches par seconde (la charge)
    num_tasks: int = 200           # longueur d'un épisode
    train_seeds: tuple = (0,)      # graines pour l'entraînement
    eval_seeds: tuple = (100,)     # graines pour l'évaluation (jamais vues à l'entraînement)

    def __post_init__(self):
        if self.arrival_rate <= 0:
            raise ValueError("arrival_rate doit être > 0")
        if self.num_tasks <= 0:
            raise ValueError("num_tasks doit être > 0")
        if set(self.train_seeds) & set(self.eval_seeds):
            raise ValueError("Les graines d'entraînement et d'évaluation doivent être différentes")

    @staticmethod
    def available(path=None) -> list:
        """Noms des scénarios définis dans le fichier."""
        with open(path or DEFAULT_PATH, encoding="utf-8") as f:
            return list(yaml.safe_load(f)["scenarios"])

    @classmethod
    def from_yaml(cls, scenario_name: str, path=None) -> "ExperimentConfig":
        with open(path or DEFAULT_PATH, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if scenario_name not in cfg["scenarios"]:
            raise ValueError(f"Scénario inconnu : {scenario_name!r}. "
                             f"Choix possibles : {list(cfg['scenarios'])}")
        return cls(scenario_name=scenario_name,
                   train_seeds=tuple(cfg["train_seeds"]),
                   eval_seeds=tuple(cfg["eval_seeds"]),
                   **cfg["scenarios"][scenario_name])

    def make_env(self, random_seed=None, **kwargs) -> EdgeCloudEnvironment:
        """Crée un environnement réglé sur ce scénario."""
        seed = self.train_seeds[0] if random_seed is None else random_seed
        env = EdgeCloudEnvironment(num_tasks=self.num_tasks, random_seed=seed,
                                   scenario=self.scenario_name, **kwargs)
        env.task_generator.params["arrival_rate"] = self.arrival_rate
        return env