"""Heuristiques de base pour le déchargement des tâches."""

from abc import ABC, abstractmethod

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

    def __init__(self, seed: int | None = None) -> None:
        super().__init__("aleatoire")
        self.rng: np.random.Generator = np.random.default_rng(seed)

    def select_action(self, obs: object) -> int:
        return int(self.rng.integers(LOCAL, CLOUD + 1))


class GreedyAgent(HeuristicAgent):
    """Agent glouton en attente de la définition de l'état."""

    def __init__(self) -> None:
        super().__init__("glouton")

    def select_action(self, obs: object) -> int:
        raise NotImplementedError(
            "La sélection gloutonne sera définie lorsque le State sera "
            "défini avec P1."
        )
