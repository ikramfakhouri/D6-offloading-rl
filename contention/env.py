"""Environnement Gymnasium avec lien réseau partagé (file FIFO par lien)."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces

from env.common import Result
from env.environment import ACTIONS, OBSERVATION_FIELDS, EdgeCloudEnvironment
from env.task import TaskStatus

# Constante de normalisation (en secondes) pour l'attente des liens dans obs[8:11]
LINK_WAIT_NORM_S = 5.0

CONTENTION_OBSERVATION_FIELDS = (
    *OBSERVATION_FIELDS,
    "wait_cloud",
    "wait_edge_0",
    "wait_edge_1",
)


class ContentionEnv(EdgeCloudEnvironment):
    """Sous-classe de EdgeCloudEnvironment modélisant un lien FIFO par destination."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._link_free_at: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        super().__init__(*args, **kwargs)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(len(CONTENTION_OBSERVATION_FIELDS),),
            dtype=np.float32,
        )
        self.state = np.zeros(len(CONTENTION_OBSERVATION_FIELDS), dtype=np.float32)

    def get_observation(self) -> np.ndarray:
        """Retourne les 8 valeurs de base + 3 attentes de lien normalisées [0, 1]."""
        if self.current_task is None:
            return np.zeros(len(CONTENTION_OBSERVATION_FIELDS), dtype=np.float32)
        base_obs = super().get_observation()
        t_now = float(self.current_task.creation_time)
        waits = np.array(
            [
                max(0.0, self._link_free_at[3] - t_now) / LINK_WAIT_NORM_S,
                max(0.0, self._link_free_at[1] - t_now) / LINK_WAIT_NORM_S,
                max(0.0, self._link_free_at[2] - t_now) / LINK_WAIT_NORM_S,
            ],
            dtype=np.float32,
        )
        return np.concatenate([base_obs, np.clip(waits, 0.0, 1.0)]).astype(np.float32)

    def estimate_delay(self, task: Any, action: int) -> float:
        """Estime le délai total (attente de lien + délai de base) sans modifier l'état."""
        action = int(action)
        node = self._select_node(action)
        base_delay = float(node.estimate_execution_time(task))
        if action == 0:
            return base_delay
        t_now = float(task.creation_time)
        link_wait = max(0.0, self._link_free_at[node.node_id] - t_now)
        return link_wait + base_delay

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        self._link_free_at = {1: 0.0, 2: 0.0, 3: 0.0}
        _, info = super().reset(seed=seed, options=options)
        self.state = self.get_observation()
        return self.state, info

    def step(self, action: int):
        if self.current_task is None:
            raise RuntimeError("Appelle reset() avant step().")
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Action invalide : {action} (attendu 0, 1 ou 2).")

        task = self.current_task
        node = self._select_node(action)

        link_wait = 0.0
        if action != 0:
            t_now = float(task.creation_time)
            link_wait = max(0.0, self._link_free_at[node.node_id] - t_now)
            tx_duration = float(task.data_size) / float(node.link.bandwidth)
            self._link_free_at[node.node_id] = max(t_now, self._link_free_at[node.node_id]) + tx_duration

        base_result = node.execute_task(task)
        total_delay = link_wait + float(base_result.delay)
        result = Result(
            node_id=base_result.node_id,
            node_type=base_result.node_type,
            delay=total_delay,
            compute_time=base_result.compute_time,
            transfer_time=link_wait + float(base_result.transfer_time),
            energy=base_result.energy,
            deadline_missed=total_delay > task.deadline,
        )

        task.status = TaskStatus.DEADLINE_MISSED if result.deadline_missed else TaskStatus.COMPLETED
        self._last_result = result
        self._last_task = task
        self._steps += 1

        reward = self.calculate_reward()
        terminated = self.is_terminated()

        if terminated:
            self.current_task = None
        else:
            next_task = self.task_generator.generate_task()
            elapsed = max(0.0, next_task.creation_time - task.creation_time)
            for n in self._all_nodes:
                n.advance_time(elapsed)
            self.current_task = next_task

        self.state = self.get_observation()
        info = {
            "task_id": task.task_id,
            "destination": ACTIONS[action],
            "node_id": node.node_id,
            "delay": result.delay,
            "energy": result.energy,
            "deadline_missed": result.deadline_missed,
            "reward": reward,
            "seed": self.random_seed,
            "scenario": self.scenario,
        }
        return self.state, reward, terminated, False, info
