"""Tests rapides des agents RL (RLAgent et DQNAgent)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agents.rl_agents import DQNAgent, PPOAgent, RLAgent
from env.environment import EdgeCloudEnvironment
from evaluate import evaluate_agent


def _make_tiny_dqn(seed: int = 0) -> DQNAgent:
    env = EdgeCloudEnvironment(num_tasks=20, random_seed=seed)
    env.reset(seed=seed)
    return DQNAgent(
        env=env,
        seed=seed,
        learning_starts=50,
        batch_size=32,
        train_freq=4,
        target_update_interval=50,
        buffer_size=500,
    )


def _sample_observations(n: int = 20, seed: int = 7) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.uniform(0.0, 1.0, size=(8,)).astype(np.float32) for _ in range(n)]


def test_rl_agent_is_abstract() -> None:
    with pytest.raises(TypeError):
        RLAgent()


def test_dqn_select_action_after_tiny_training() -> None:
    agent = _make_tiny_dqn(seed=0)
    agent.train(timesteps=300)

    obs, _ = agent.env.reset(seed=1)
    action = agent.select_action(obs)
    assert type(action) is int
    assert action in {0, 1, 2}


def test_dqn_save_and_load_preserve_actions(tmp_path: Path) -> None:
    agent = _make_tiny_dqn(seed=0)
    agent.train(timesteps=300)

    observations = _sample_observations(20, seed=11)
    actions_before = [agent.select_action(obs) for obs in observations]

    model_path = tmp_path / "dqn_test.zip"
    agent.save_model(model_path)
    assert model_path.exists()

    reloaded = DQNAgent(env=None, device="cpu")
    reloaded.load_model(model_path)
    actions_after = [reloaded.select_action(obs) for obs in observations]

    assert actions_after == actions_before


def test_dqn_same_seed_same_training_gives_same_actions() -> None:
    observations = _sample_observations(20, seed=19)

    first = _make_tiny_dqn(seed=42)
    first.train(timesteps=300)
    first_actions = [first.select_action(obs) for obs in observations]

    second = _make_tiny_dqn(seed=42)
    second.train(timesteps=300)
    second_actions = [second.select_action(obs) for obs in observations]

    assert first_actions == second_actions


def test_dqn_update_network_raises_not_implemented() -> None:
    agent = _make_tiny_dqn(seed=0)
    with pytest.raises(NotImplementedError):
        agent.update_network()


def test_dqn_evaluates_with_evaluate_agent() -> None:
    agent = _make_tiny_dqn(seed=0)
    agent.train(timesteps=300)

    rows = evaluate_agent(
        agent=agent,
        agent_name="DQN",
        scenario_name="charge_moyenne",
        seeds=[0],
        num_tasks=10,
    )
    assert len(rows) == 1
    assert rows[0]["agent"] == "DQN"
    assert rows[0]["num_tasks"] == 10
def test_ppo_select_action_is_valid_int():
    from agents.rl_agents import PPOAgent
    from evaluate import create_env
    env = create_env("charge_moyenne", num_tasks=20)
    agent = PPOAgent(env, seed=0, n_steps=64, batch_size=32)
    agent.train(128)
    obs, _ = env.reset(seed=0)
    action = agent.select_action(obs)
    assert type(action) is int and action in (0, 1, 2)
def test_ppo_save_and_load_preserve_actions(tmp_path: Path) -> None:
    env = EdgeCloudEnvironment(num_tasks=20, random_seed=0)
    env.reset(seed=0)
    agent = PPOAgent(env=env, seed=0, n_steps=64, batch_size=32)
    agent.train(timesteps=128)
    observations = _sample_observations(20, seed=11)
    before = [agent.select_action(o) for o in observations]

    path = tmp_path / "ppo_test.zip"
    agent.save_model(path)
    reloaded = PPOAgent(env=None, device="cpu")
    reloaded.load_model(path)
    assert [reloaded.select_action(o) for o in observations] == before


def test_ppo_update_policy_raises_not_implemented() -> None:
    env = EdgeCloudEnvironment(num_tasks=20, random_seed=0)
    agent = PPOAgent(env=env, seed=0, n_steps=64, batch_size=32)
    with pytest.raises(NotImplementedError):
        agent.update_policy()