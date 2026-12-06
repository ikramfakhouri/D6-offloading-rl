"""Environnement Gymnasium d'offloading Edge–Cloud (package Simulation Environment).

Conforme au contrat d'interface D6 v0.1 (docs/interfaces.md) :
- cibles : local, edge, cloud  -> 3 actions (0, 1, 2)
- info contient : delay (s), energy (J), deadline_missed, reward, seed, scenario...
  La conversion vers les unités MQTT (ms, Mo, Mcycles) se fera dans l'adaptateur MQTT.
"""
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.nodes import build_nodes
from env.reward import RewardCalculator
from env.task import TaskStatus
from env.task_generator import TaskGenerator

CONFIGS = Path(__file__).resolve().parent.parent / "configs"

# Ordre des valeurs de l'observation
OBSERVATION_FIELDS = (
    "data_size", "cpu_cycles", "deadline", "priority",
    "load_local", "load_edge_1", "load_edge_2", "load_cloud",
)
# Actions de l'agent (mêmes noms que le champ `cible` du contrat)
ACTIONS = {0: "local", 1: "edge", 2: "cloud"}


class EdgeCloudEnvironment(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, num_tasks: int = 200, random_seed: int = 0,
                 nodes_path=None, tasks_path=None, reward_path=None,
                 scenario: str = "default"):
        super().__init__()
        self.num_tasks = num_tasks
        self.random_seed = random_seed
        self.scenario = scenario
        self.nodes_path = str(nodes_path or CONFIGS / "nodes.yaml")
        self.tasks_path = str(tasks_path or CONFIGS / "tasks.yaml")
        self.reward_path = str(reward_path or CONFIGS / "reward.yaml")

        self.task_generator = TaskGenerator.from_yaml(self.tasks_path)
        self.task_generator.set_seed(random_seed)
        self.reward_calculator = RewardCalculator.from_yaml(self.reward_path)

        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(len(OBSERVATION_FIELDS),), dtype=np.float32)

        self.state = np.zeros(len(OBSERVATION_FIELDS), dtype=np.float32)
        self.current_task = None
        self._steps = 0
        self._last_result = None
        self._last_task = None
        self._build_nodes()

    # ------------------------------------------------------------------ nœuds
    def _build_nodes(self) -> None:
        nodes = build_nodes(self.nodes_path)
        self.local = nodes["local"]
        self.edges = nodes["edge"]
        self.cloud = nodes["cloud"]
        if len(self.edges) != 2:
            raise ValueError("L'environnement attend exactement 2 nœuds edge.")
        self._all_nodes = [self.local, *self.edges, self.cloud]

    def _select_node(self, action: int):
        if action == 0:
            return self.local
        if action == 1:                       # edge le moins chargé
            return min(self.edges, key=lambda n: n.current_load)
        return self.cloud

    # ------------------------------------------------------------ observation
    def get_observation(self) -> np.ndarray:
        task = self.current_task
        if task is None:                      # fin d'épisode
            return np.zeros(len(OBSERVATION_FIELDS), dtype=np.float32)
        p = self.task_generator.params
        obs = np.array([
            task.data_size / p["data_size"]["max"],
            task.cpu_cycles / p["cpu_cycles"]["max"],
            task.deadline / p["deadline"]["max"],
            task.priority / max(p["priorities"]),
            self.local.current_load,
            self.edges[0].current_load,
            self.edges[1].current_load,
            self.cloud.current_load,
        ], dtype=np.float32)
        return np.clip(obs, 0.0, 1.0)

    # ------------------------------------------------------- coût et récompense
    def calculate_cost(self) -> float:
        if self._last_result is None:
            return 0.0
        return self.reward_calculator.cost(self._last_result, self._last_task)

    def calculate_reward(self) -> float:
        if self._last_result is None:
            return 0.0
        return self.reward_calculator.reward(self._last_result, self._last_task)

    def is_terminated(self) -> bool:
        return self._steps >= self.num_tasks

    # ------------------------------------------------------------ API Gymnasium
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.random_seed = seed
            self.task_generator.set_seed(seed)
        self._build_nodes()
        self._steps = 0
        self._last_result = None
        self._last_task = None
        self.current_task = self.task_generator.generate_task()
        self.state = self.get_observation()
        return self.state, {"task_id": self.current_task.task_id,
                            "seed": self.random_seed, "scenario": self.scenario}

    def step(self, action):
        if self.current_task is None:
            raise RuntimeError("Appelle reset() avant step().")
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Action invalide : {action} (attendu 0, 1 ou 2).")

        task = self.current_task
        node = self._select_node(action)
        result = node.execute_task(task)
        task.status = (TaskStatus.DEADLINE_MISSED if result.deadline_missed
                       else TaskStatus.COMPLETED)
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
            for n in self._all_nodes:         # le temps passe : les charges baissent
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