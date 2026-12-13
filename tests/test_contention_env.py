"""Tests de ContentionEnv (lien partagé par destination) et GreedyAgent conscient du lien."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from agents.heuristics import CLOUD, GreedyAgent
from contention.env import ContentionEnv
from env.environment import EdgeCloudEnvironment
from env.task import Task

DEST_TO_ACTION = {"local": 0, "edge": 1, "cloud": 2}
ROOT_DIR = Path(__file__).resolve().parent.parent


def test_single_task_matches_base_environment() -> None:
    base = EdgeCloudEnvironment(num_tasks=10, random_seed=0)
    cont = ContentionEnv(num_tasks=10, random_seed=0)
    base.reset(seed=0)
    cont.reset(seed=0)

    _, r_base, _, _, info_base = base.step(2)
    _, r_cont, _, _, info_cont = cont.step(2)
    assert info_cont["delay"] == pytest.approx(info_base["delay"])
    assert r_cont == pytest.approx(r_base)


def test_two_close_cloud_tasks_add_residual_link_wait() -> None:
    env = ContentionEnv(num_tasks=5, random_seed=0)
    env.reset(seed=0)
    # Tâche 1 : 20 Mbit sur cloud (20 Mbit/s) -> occupe le lien pendant 1.0 s
    env.current_task = Task.generate(0, data_size=20.0, cpu_cycles=0.1, deadline=5.0, creation_time=0.0)
    _, _, _, _, info1 = env.step(2)
    assert info1["delay"] == pytest.approx(1.0 + 0.060 + 0.1 / 30.0, rel=1e-4)

    # Tâche 2 à t=0.2 s : attente résiduelle = 1.0 - 0.2 = 0.8 s
    env.current_task = Task.generate(1, data_size=10.0, cpu_cycles=0.1, deadline=5.0, creation_time=0.2)
    obs_before = env.get_observation()
    assert obs_before[8] == pytest.approx(0.8 / 5.0, rel=1e-4)

    _, _, _, _, info2 = env.step(2)
    base_d2 = env.cloud.estimate_execution_time(
        Task.generate(1, data_size=10.0, cpu_cycles=0.1, deadline=5.0, creation_time=0.2)
    )
    # Le délai réel inclut l'attente lien 0.8 s + le délai de base (avec charge légèrement montée)
    assert info2["delay"] >= 0.8 + 10.0 / 20.0 + 0.060
    assert base_d2 > 0.0


def test_links_are_independent() -> None:
    env = ContentionEnv(num_tasks=5, random_seed=0)
    env.reset(seed=0)
    env.current_task = Task.generate(0, data_size=40.0, cpu_cycles=0.1, deadline=5.0, creation_time=0.0)
    env.step(2)  # sature le lien cloud (2.0 s)

    env.current_task = Task.generate(1, data_size=10.0, cpu_cycles=1.0, deadline=5.0, creation_time=0.1)
    obs = env.get_observation()
    assert obs[8] > 0.0        # cloud occupé
    assert obs[9] == 0.0       # edge-0 libre
    assert obs[10] == 0.0      # edge-1 libre


def test_observation_has_11_values_and_reset_clears_links() -> None:
    env = ContentionEnv(num_tasks=5, random_seed=0)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.shape == (11,)
    assert obs.shape == (11,)
    assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
    assert np.all(obs[8:] == 0.0)

    env.step(2)
    obs_after, _ = env.reset(seed=0)
    assert np.all(obs_after[8:] == 0.0)


def test_contention_env_is_reproducible() -> None:
    def run_traj():
        env = ContentionEnv(num_tasks=15, random_seed=42)
        env.reset(seed=42)
        return [env.step(i % 3)[1] for i in range(15)]

    assert run_traj() == run_traj()


def test_greedy_avoids_saturated_cloud_with_estimate_delay() -> None:
    env = ContentionEnv(num_tasks=5, random_seed=0)
    env.reset(seed=0)
    # Sature le lien cloud pendant 4 s
    env.current_task = Task.generate(0, data_size=80.0, cpu_cycles=0.1, deadline=5.0, creation_time=0.0)
    env.step(2)

    # Tâche suivante à t=0.1 s : sans contention cloud serait rapide, mais avec 3.9 s d'attente il doit être évité
    env.current_task = Task.generate(1, data_size=0.5, cpu_cycles=8.0, deadline=5.0, creation_time=0.1)
    agent = GreedyAgent()
    agent.bind_env(env)
    action = agent.select_action(env.get_observation())
    assert action != CLOUD


def test_validation_against_cluster_replay_csv() -> None:
    csv_path = ROOT_DIR / "results" / "rejeu_boucle_ouverte" / "replay_glouton_charge_elevee_100.csv"
    if not csv_path.exists():
        pytest.skip("CSV de rejeu absent")
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    env = ContentionEnv(num_tasks=len(rows), random_seed=100)
    env.task_generator.params["arrival_rate"] = 10.0
    env.reset(seed=100)

    sim_tx, meas_tx = [], []
    for row in rows:
        action = DEST_TO_ACTION[row["cible"]]
        _, _, _, _, _ = env.step(action)
        if action == CLOUD:
            sim_tx.append(float(env._last_result.transfer_time))
            meas_tx.append(float(row["transfer_time_s"]))

    sim_arr = np.array(sim_tx)
    meas_arr = np.array(meas_tx)
    mae = float(np.mean(np.abs(sim_arr - meas_arr)))
    corr = float(np.corrcoef(sim_arr, meas_arr)[0, 1])
    assert corr > 0.5 and mae < 5.0
