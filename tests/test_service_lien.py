"""Tests de parité 11 valeurs pour DecisionService et cluster/replay.py (_lien)."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from agents.heuristics import GreedyAgent
from agents.rl_agents import DQNAgent
from cluster.replay import replay_episode
from contention.env import ContentionEnv
from env.environment import ACTIONS
from evaluate import create_env
from scripts.mqtt_adapter import build_task_message
from service.decision_service import DecisionService

DEST_TO_ACTION = {label: code for code, label in ACTIONS.items()}
BASE_UTC = datetime(2026, 12, 13, 10, 0, 0, tzinfo=timezone.utc)


def _train_tiny_dqn_11(tmp_path: Path, seed: int = 0) -> Path:
    env = create_env("charge_elevee_lien", num_tasks=30, random_seed=seed, env_kind="contention")
    env.reset(seed=seed)
    agent = DQNAgent(
        env=env,
        seed=seed,
        learning_starts=40,
        batch_size=16,
        train_freq=4,
        target_update_interval=40,
        buffer_size=300,
    )
    agent.train(timesteps=300)
    path = tmp_path / "dqn_11.zip"
    agent.save_model(path)
    return path


def test_parity_11_values_with_contention_env(tmp_path: Path) -> None:
    model_path = _train_tiny_dqn_11(tmp_path, seed=0)
    service = DecisionService(model_path=model_path, agent_type="DQN")
    assert service.obs_dim == 11

    env = create_env("charge_elevee_lien", num_tasks=30, random_seed=0, env_kind="contention")
    env_obs, _ = env.reset(seed=0)

    done = False
    steps = 0
    while not done:
        task = env.current_task
        ts = (BASE_UTC + timedelta(seconds=steps * 0.02)).isoformat().replace("+00:00", "Z")
        msg = build_task_message(task, scenario="charge_elevee_lien", seed=0, ts=ts)
        decision = service.decide(msg)

        # Tolérance 2e-4 due aux arrondis à 3 décimales de build_task_message
        assert service.last_observation is not None
        assert service.last_observation.shape == (11,)
        assert np.allclose(service.last_observation, env_obs, atol=2e-4)

        action = DEST_TO_ACTION[decision["cible"]]
        assert action == service.agent.select_action(env_obs)
        env_obs, _, done, _, _ = env.step(action)
        steps += 1
    assert steps == 30


def test_11_values_cloud_wait_in_observation_and_reset_clears_links(tmp_path: Path) -> None:
    model_path = _train_tiny_dqn_11(tmp_path, seed=1)
    service = DecisionService(model_path=model_path, agent_type="DQN")

    # Force le modèle à choisir cloud sur la 1ère tâche
    service.agent.select_action = lambda obs: 2  # type: ignore[method-assign]
    msg1 = {
        "id": "t-1",
        "timestamp": "2026-12-13T10:00:00.000Z",
        "taille": 20.0,
        "complexite": 0.5,
        "echeance": 5000.0,
        "priorite": 1,
        "creation_time": 0.0,
    }
    service.decide(msg1)  # occupe le lien cloud (20 Mbit / 20 Mbit/s = 1.0 s)

    msg2 = {**msg1, "id": "t-2", "creation_time": 0.2}
    obs2 = service.build_observation(msg2)
    assert obs2.shape == (11,)
    assert obs2[8] == pytest.approx(0.8 / 5.0, rel=1e-4)

    service.reset_state()
    obs_reset = service.build_observation(msg2)
    assert np.allclose(obs_reset[8:], 0.0)


def test_greedy_in_replay_uses_estimate_delay() -> None:
    called = {"count": 0}

    class FakeContentionEnv:
        def estimate_delay(self, task, action: int) -> float:
            called["count"] += 1
            return [5.0, 0.2, 4.0][action]

    agent = GreedyAgent()
    agent.bind_env(FakeContentionEnv())
    assert agent.evaluate_destination(object()) == [5.0, 0.2, 4.0]
    assert called["count"] == 3


def test_replay_dry_run_lien_glouton_and_dqn_11(tmp_path: Path) -> None:
    out_glo = replay_episode(
        policy="glouton",
        scenario="charge_elevee_lien",
        seed=100,
        num_tasks=10,
        dry_run=True,
        output_dir=tmp_path,
    )
    assert out_glo.exists()

    model_path = _train_tiny_dqn_11(tmp_path, seed=2)
    out_dqn = replay_episode(
        policy="DQN",
        scenario="charge_elevee_lien",
        seed=100,
        num_tasks=10,
        model_path=model_path,
        dry_run=True,
        output_dir=tmp_path,
    )
    assert out_dqn.exists()
    with out_dqn.open("r", encoding="utf-8", newline="") as f:
        assert len(list(csv.DictReader(f))) == 10
