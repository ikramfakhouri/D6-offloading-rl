"""Validation globale de l'environnement (Tâche 9) : robustesse, reproductibilité,
compatibilité avec le contrat (JSON) et avec Stable-Baselines3."""
import json

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from env.experiment_config import ExperimentConfig

SCENARIOS = ExperimentConfig.available()


def make(name, num_tasks=None):
    env = ExperimentConfig.from_yaml(name).make_env()
    if num_tasks is not None:
        env.num_tasks = num_tasks
    return env


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_check_env_on_every_scenario(scenario):
    check_env(make(scenario, num_tasks=30))


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_random_agent_plays_1000_steps(scenario):
    env = make(scenario, num_tasks=1000)
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=100)
    steps, terminated = 0, False
    while not terminated:
        obs, reward, terminated, truncated, info = env.step(int(rng.integers(0, 3)))
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward) and reward <= 0.0
        assert truncated is False
        steps += 1
    assert steps == 1000


def test_loads_stay_within_bounds_when_overloaded():
    env = make("charge_elevee", num_tasks=500)
    env.reset(seed=100)
    done = False
    while not done:
        obs, _, done, _, _ = env.step(0)          # tout en Local : on sature le nœud
        for node in env._all_nodes:
            assert 0.0 <= node.current_load <= node.max_load
        assert np.all(np.isfinite(obs)) and obs.min() >= 0.0 and obs.max() <= 1.0


def test_observation_is_float32():
    obs, _ = make("charge_moyenne").reset(seed=0)
    assert obs.dtype == np.float32 and obs.shape == (8,)


def record(seed, n=60):
    env = make("charge_elevee", num_tasks=n)
    obs, _ = env.reset(seed=seed)
    rows = [obs.copy()]
    infos = []
    for i in range(n):
        obs, reward, _, _, info = env.step(i % 3)
        rows.append(obs.copy())
        infos.append((reward, info))
    return np.array(rows), infos


def test_full_trajectory_is_reproducible():
    obs_a, infos_a = record(seed=101)
    obs_b, infos_b = record(seed=101)
    assert np.array_equal(obs_a, obs_b)
    assert infos_a == infos_b


def test_different_seeds_give_different_trajectories():
    obs_a, _ = record(seed=101)
    obs_b, _ = record(seed=102)
    assert not np.array_equal(obs_a, obs_b)


def test_reset_with_same_seed_gives_same_first_observation():
    env = make("charge_faible")
    first, _ = env.reset(seed=7)
    env.step(1)
    again, _ = env.reset(seed=7)
    assert np.array_equal(first, again)


@pytest.mark.parametrize("action", [0, 1, 2])
def test_info_is_json_serializable(action):
    """Le contrat MQTT est en JSON : info doit pouvoir être publié tel quel."""
    env = make("charge_elevee", num_tasks=20)
    env.reset(seed=0)
    done = False
    while not done:
        _, _, done, _, info = env.step(action)
        json.dumps(info)


def test_step_after_end_of_episode_raises():
    env = make("charge_faible", num_tasks=3)
    env.reset(seed=0)
    for _ in range(3):
        env.step(0)
    with pytest.raises(RuntimeError):
        env.step(0)


def test_reset_after_end_of_episode_restarts():
    env = make("charge_faible", num_tasks=3)
    env.reset(seed=0)
    for _ in range(3):
        env.step(0)
    obs, _ = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    env.step(0)


# ----------------------------------------------------- compatibilité Stable-Baselines3
def play_with_model(model, env):
    obs, _ = env.reset(seed=100)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        assert int(action) in (0, 1, 2)
        obs, _, done, _, _ = env.step(int(action))


def test_ppo_trains_and_plays():
    sb3 = pytest.importorskip("stable_baselines3")
    env = make("charge_moyenne", num_tasks=100)
    model = sb3.PPO("MlpPolicy", env, n_steps=64, batch_size=32, n_epochs=2,
                    seed=0, verbose=0)
    model.learn(total_timesteps=256)
    play_with_model(model, make("charge_moyenne", num_tasks=100))


def test_dqn_trains_and_plays():
    sb3 = pytest.importorskip("stable_baselines3")
    env = make("charge_moyenne", num_tasks=100)
    model = sb3.DQN("MlpPolicy", env, learning_starts=64, buffer_size=1000,
                    batch_size=32, seed=0, verbose=0)
    model.learn(total_timesteps=300)
    play_with_model(model, make("charge_moyenne", num_tasks=100))