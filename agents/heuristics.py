"""Heuristiques de base pour le déchargement des tâches."""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

LOCAL = 0
EDGE = 1
CLOUD = 2


class HeuristicAgent(ABC):
    """Interface commune des agents heuristiques."""

    def __init__(self, strategy_name: str) -> None:
        self.strategy_name = strategy_name

    @abstractmethod
    def select_action(self, obs: object) -> int:
        """Sélectionne une destination pour la tâche."""

    def evaluate_destination(self, task: object) -> float:
        """Évalue une destination lorsque le format de l'observation sera défini."""
        raise NotImplementedError(
            "Cette méthode sera définie lorsque le format de l'observation "
            "sera fixé avec P1."
        )


class AllLocalAgent(HeuristicAgent):
    """Envoie toujours les tâches en local."""

    def __init__(self) -> None:
        super().__init__("tout_local")

    def select_action(self, obs: object) -> int:
        return LOCAL


class AllCloudAgent(HeuristicAgent):
    """Envoie toujours les tâches vers le cloud."""

    def __init__(self) -> None:
        super().__init__("tout_cloud")

    def select_action(self, obs: object) -> int:
        return CLOUD


class RandomAgent(HeuristicAgent):
    """Choisit une destination au hasard."""

    def __init__(self, seed: int | None = None, reseed_per_episode: bool = False) -> None:
        super().__init__("aleatoire")
        self.reseed_per_episode = reseed_per_episode
        self.rng: np.random.Generator = np.random.default_rng(seed)

    def reseed(self, seed: int) -> None:
        """Réinitialise le générateur aléatoire avec `seed`."""
        self.rng = np.random.default_rng(seed)

    def bind_env(self, env: object) -> None:
        """Si `reseed_per_episode=True`, réinitialise le RNG sur `env.random_seed`."""
        if self.reseed_per_episode:
            seed = getattr(env, "random_seed", None)
            if seed is not None:
                self.reseed(int(seed))

    def select_action(self, obs: object) -> int:
        return int(self.rng.integers(LOCAL, CLOUD + 1))


class GreedyAgent(HeuristicAgent):
    """Agent glouton minimisant le délai d'exécution immédiat."""

    def __init__(self) -> None:
        super().__init__("glouton")
        self._env: Any = None

    def bind_env(self, env: object) -> None:
        """Associe un environnement pour lire la tâche courante et les nœuds."""
        self._env = env

    def evaluate_destination(self, task: object) -> list[float]:
        """Retourne les délais estimés [local, edge min-charge, cloud] pour `task`."""
        if self._env is None:
            raise RuntimeError(
                "Aucun environnement lié à GreedyAgent : appelez bind_env(env) d'abord."
            )
        if hasattr(self._env, "estimate_delay"):
            return [float(self._env.estimate_delay(task, a)) for a in (LOCAL, EDGE, CLOUD)]
        best_edge = min(self._env.edges, key=lambda node: node.current_load)
        candidates = (self._env.local, best_edge, self._env.cloud)
        return [float(node.estimate_execution_time(task)) for node in candidates]

    def select_action(self, obs: object) -> int:
        """Choisit la destination de délai estimé minimal (0=local, 1=edge, 2=cloud)."""
        if self._env is None:
            raise RuntimeError(
                "Aucun environnement lié à GreedyAgent : appelez bind_env(env) d'abord."
            )
        task = self._env.current_task
        if task is None:
            raise RuntimeError(
                "Aucune tâche courante dans l'environnement : appelez env.reset() d'abord."
            )
        delays = self.evaluate_destination(task)
        return int(np.argmin(delays))


class AnticipatifAgent(HeuristicAgent):
    """Agent anticipatif (reprise exacte de scripts/calibrate.py::choose('anticipatif'))."""

    def __init__(self) -> None:
        super().__init__("anticipatif")
        self._env: Any = None

    def bind_env(self, env: object) -> None:
        """Associe un environnement pour lire la tâche courante et les nœuds."""
        self._env = env

    def evaluate_destination(self, task: object) -> list[float]:
        """Calcule le score anticipatif [local, edge min-charge, cloud] pour `task`."""
        if self._env is None:
            raise RuntimeError(
                "Aucun environnement lié à AnticipatifAgent : appelez bind_env(env) d'abord."
            )
        best_edge = min(self._env.edges, key=lambda node: node.current_load)
        candidates = (self._env.local, best_edge, self._env.cloud)
        scores: list[float] = []
        for node in candidates:
            delay = float(node.estimate_execution_time(task))
            load_added = task.cpu_cycles / (node.cpu_capacity * node.load_window)
            late = 5.0 if delay > task.deadline else 0.0
            scores.append(delay + 0.1 * float(node.energy(task)) + 3.0 * load_added + late)
        return scores

    def select_action(self, obs: object) -> int:
        """Choisit la destination minimisant le score anticipatif (0=local, 1=edge, 2=cloud)."""
        if self._env is None:
            raise RuntimeError(
                "Aucun environnement lié à AnticipatifAgent : appelez bind_env(env) d'abord."
            )
        task = self._env.current_task
        if task is None:
            raise RuntimeError(
                "Aucune tâche courante dans l'environnement : appelez env.reset() d'abord."
            )
        return int(np.argmin(self.evaluate_destination(task)))
