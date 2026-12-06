import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from env.environment import EdgeCloudEnvironment


def make_env(num_tasks=50):
    return EdgeCloudEnvironment(num_tasks=num_tasks)


def test_check_env():
    check_env(make_env())


def test_action_space_is_discrete_3():
    assert make_env().action_space.n == 3


def test_observation_space():
    space = make_env().observation_space
    assert space.shape == (8,)
    assert space.dtype == np.float32


def test_reset_returns_valid_observation():
    env = make_env()
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert isinstance(info, dict)


def test_episode_length():
    env = make_env(num_tasks=50)
    env.reset(seed=0)
    steps, terminated = 0, False
    while not terminated:
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        assert truncated is False
        steps += 1
    assert steps == 50


def run(seed, n=30):
    env = make_env(num_tasks=n)
    env.reset(seed=seed)
    actions = np.random.default_rng(0).integers(0, 3, size=n)
    return [env.step(int(a))[1] for a in actions]


def test_same_seed_same_trajectory():
    assert run(42) == run(42)


def test_different_seed_different_observation():
    a, _ = make_env().reset(seed=1)
    b, _ = make_env().reset(seed=2)
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("action", [0, 1, 2])
def test_all_actions_work(action):
    env = make_env()
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(action)
    assert env.observation_space.contains(obs)
    assert np.isfinite(reward)


def test_info_keys():
    env = make_env()
    env.reset(seed=0)
    _, _, _, _, info = env.step(0)
    expected = {"task_id", "destination", "node_id", "delay", "energy",
            "deadline_missed", "reward", "seed", "scenario"}
    assert expected <= set(info)


def test_load_increases_on_chosen_node():
    env = make_env()
    env.reset(seed=0)
    obs, *_ = env.step(0)                 # on envoie en Local
    assert obs[4] > 0.0                   # charge Local
    assert obs[7] == 0.0                  # charge Cloud inchangée


def test_edge_action_balances_between_two_edges():
    env = make_env()
    env.reset(seed=0)
    first = env.step(1)[4]["node_id"]
    second = env.step(1)[4]["node_id"]
    assert first != second


def test_invalid_action_raises():
    env = make_env()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(5)


def test_reset_clears_loads():
    env = make_env()
    env.reset(seed=0)
    for _ in range(10):
        env.step(0)
    obs, _ = env.reset(seed=0)
    assert obs[4:].sum() == 0.0


def test_step_before_reset_raises():
    with pytest.raises(RuntimeError):
        make_env().step(0)

def test_info_contains_seed_and_scenario():
    env = EdgeCloudEnvironment(num_tasks=5, scenario="charge_elevee")
    env.reset(seed=42)
    info = env.step(0)[4]
    assert info["seed"] == 42
    assert info["scenario"] == "charge_elevee"