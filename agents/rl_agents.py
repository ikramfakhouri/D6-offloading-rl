"""Agents par apprentissage par renforcement (RLAgent et DQNAgent)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Self

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN

DEFAULT_POLICY = "MlpPolicy"
DEFAULT_DEVICE = "cpu"
DEFAULT_LEARNING_RATE = 5e-4
DEFAULT_BUFFER_SIZE = 50_000
DEFAULT_LEARNING_STARTS = 1_000
DEFAULT_BATCH_SIZE = 64
DEFAULT_GAMMA = 0.95
DEFAULT_TRAIN_FREQ = 4
DEFAULT_TARGET_UPDATE_INTERVAL = 500
DEFAULT_EXPLORATION_FRACTION = 0.3
DEFAULT_EXPLORATION_FINAL_EPS = 0.05
DQN_STRATEGY_NAME = "DQN"


class RLAgent(ABC):
    """Interface abstraite commune aux agents d'apprentissage par renforcement."""

    _model_cls: type[Any] | None = None

    def __init__(
        self,
        env: gym.Env | None = None,
        seed: int | None = None,
        device: str = DEFAULT_DEVICE,
    ) -> None:
        self.env = env
        self.seed = seed
        self.device = device
        self.model: Any = None
        self.state: Any = None
        self.action: int | None = None
        self.reward: float | None = None

    @abstractmethod
    def select_action(self, obs: object) -> int:
        """Sélectionne une action entière pour l'observation donnée."""

    @abstractmethod
    def train(self, timesteps: int, **kwargs: Any) -> Self:
        """Entraîne l'agent pendant `timesteps` pas de simulation."""

    def save_model(self, path: str | Path) -> Path:
        """Sauvegarde le modèle Stable-Baselines3 vers `path`."""
        if self.model is None:
            raise RuntimeError("Aucun modèle initialisé à sauvegarder.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(target))
        return target

    def load_model(self, path: str | Path) -> Self:
        """Recharge un modèle sauvegardé sans relancer d'entraînement."""
        if self._model_cls is None:
            raise RuntimeError("Aucune classe de modèle associée à cet agent.")
        self.model = self._model_cls.load(str(path), env=self.env, device=self.device)
        return self


class DQNAgent(RLAgent):
    """Agent DQN basé sur Stable-Baselines3."""

    _model_cls = DQN

    def __init__(
        self,
        env: gym.Env | None = None,
        seed: int | None = None,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        buffer_size: int = DEFAULT_BUFFER_SIZE,
        learning_starts: int = DEFAULT_LEARNING_STARTS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        gamma: float = DEFAULT_GAMMA,
        train_freq: int = DEFAULT_TRAIN_FREQ,
        target_update_interval: int = DEFAULT_TARGET_UPDATE_INTERVAL,
        exploration_fraction: float = DEFAULT_EXPLORATION_FRACTION,
        exploration_final_eps: float = DEFAULT_EXPLORATION_FINAL_EPS,
        policy: str = DEFAULT_POLICY,
        device: str = DEFAULT_DEVICE,
        verbose: int = 0,
    ) -> None:
        super().__init__(env=env, seed=seed, device=device)
        self.strategy_name = DQN_STRATEGY_NAME
        if env is not None:
            self.model = DQN(
                policy=policy,
                env=env,
                learning_rate=learning_rate,
                buffer_size=buffer_size,
                learning_starts=learning_starts,
                batch_size=batch_size,
                gamma=gamma,
                train_freq=train_freq,
                target_update_interval=target_update_interval,
                exploration_fraction=exploration_fraction,
                exploration_final_eps=exploration_final_eps,
                seed=seed,
                device=device,
                verbose=verbose,
            )

    @property
    def replay_buffer(self) -> Any:
        """Tampon de rejeu géré par Stable-Baselines3."""
        if self.model is None:
            raise RuntimeError("Aucun modèle DQN initialisé.")
        return self.model.replay_buffer

    @property
    def target_network(self) -> Any:
        """Réseau cible (`q_net_target`) géré par Stable-Baselines3."""
        if self.model is None:
            raise RuntimeError("Aucun modèle DQN initialisé.")
        return self.model.q_net_target

    @property
    def epsilon(self) -> float:
        """Taux d'exploration courant (`exploration_rate`) du modèle DQN."""
        if self.model is None:
            raise RuntimeError("Aucun modèle DQN initialisé.")
        return float(self.model.exploration_rate)

    def select_action(self, obs: object) -> int:
        """Prédit l'action déterministe pour `obs` et renvoie un `int` natif."""
        if self.model is None:
            raise RuntimeError(
                "Aucun modèle DQN chargé : fournissez un env ou appelez load_model(path)."
            )
        action, _ = self.model.predict(obs, deterministic=True)
        action_int = int(np.asarray(action).item())
        self.state = obs
        self.action = action_int
        return action_int

    def update_network(self) -> None:
        """Non exposée séparément : la mise à jour est gérée dans `model.learn()`."""
        raise NotImplementedError(
            "La mise à jour du réseau DQN et du réseau cible est gérée "
            "automatiquement par Stable-Baselines3 dans model.learn()."
        )

    def train(
        self,
        timesteps: int,
        callback: Any = None,
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    ) -> Self:
        """Entraîne le modèle DQN via `model.learn()`."""
        if self.model is None:
            raise RuntimeError("Impossible d'entraîner DQNAgent sans environnement initialisé.")
        self.model.learn(
            total_timesteps=timesteps,
            callback=callback,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )
        return self
