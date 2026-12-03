"""Générateur de tâches reproductible (package Task Management)."""
import copy

import numpy as np
import yaml

from env.task import Task

SUPPORTED_DISTRIBUTIONS = ("uniform", "lognormal")

DEFAULT_PARAMS = {
    "arrival_rate": 2.0,
    "data_size": {"min": 0.5, "max": 20.0},
    "cpu_cycles": {"min": 0.1, "max": 10.0},
    "deadline": {"min": 0.5, "max": 5.0},
    "priorities": [1, 2, 3],
}


class TaskGenerator:
    def __init__(self, task_distribution: str = "uniform",
                 random_seed: int = 0, params: dict | None = None):
        if task_distribution not in SUPPORTED_DISTRIBUTIONS:
            raise ValueError(
                f"Distribution inconnue : {task_distribution!r}. "
                f"Choix possibles : {SUPPORTED_DISTRIBUTIONS}")
        self.task_distribution = task_distribution
        self.params = copy.deepcopy(DEFAULT_PARAMS)
        for key, value in (params or {}).items():
            if isinstance(value, dict):
                self.params[key].update(value)
            else:
                self.params[key] = value
        self.set_seed(random_seed)

    @classmethod
    def from_yaml(cls, path: str) -> "TaskGenerator":
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        distribution = cfg.pop("task_distribution", "uniform")
        seed = cfg.pop("random_seed", 0)
        return cls(distribution, seed, cfg)

    def set_seed(self, seed: int) -> None:
        """Réinitialise le générateur : mêmes tâches pour une même graine."""
        self.random_seed = seed
        self._rng = np.random.default_rng(seed)
        self._next_id = 0
        self._clock = 0.0

    def _sample(self, name: str) -> float:
        low = self.params[name]["min"]
        high = self.params[name]["max"]
        if self.task_distribution == "uniform":
            return float(self._rng.uniform(low, high))
        # lognormal : beaucoup de petites valeurs, quelques grosses
        mu = np.log(np.sqrt(low * high))
        sigma = np.log(high / low) / 4
        return float(np.clip(self._rng.lognormal(mu, sigma), low, high))

    def generate_task(self) -> Task:
        self._clock += float(self._rng.exponential(1.0 / self.params["arrival_rate"]))
        task = Task.generate(
            task_id=self._next_id,
            data_size=self._sample("data_size"),
            cpu_cycles=self._sample("cpu_cycles"),
            deadline=self._sample("deadline"),
            priority=int(self._rng.choice(self.params["priorities"])),
            creation_time=self._clock,
        )
        self._next_id += 1
        return task

    def generate_batch(self, n: int) -> list[Task]:
        return [self.generate_task() for _ in range(n)]