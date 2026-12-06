"""Tests des agents heuristiques."""

import pytest

from agents.heuristics import (
    AllCloudAgent,
    AllLocalAgent,
    GreedyAgent,
    HeuristicAgent,
    RandomAgent,
)
from env.environment import EdgeCloudEnvironment


def test_heuristic_agent_is_abstract() -> None:
    with pytest.raises(TypeError):
        HeuristicAgent("x")


def test_fixed_destination_agents() -> None:
    assert AllLocalAgent().select_action(None) == 0
    assert AllCloudAgent().select_action(None) == 2


def test_select_action_returns_native_int() -> None:
    agents = (AllLocalAgent(), AllCloudAgent(), RandomAgent(seed=1))

    for agent in agents:
        assert type(agent.select_action(None)) is int


def test_random_agent_actions_are_valid() -> None:
    agent = RandomAgent(seed=1)

    assert {agent.select_action(None) for _ in range(1000)} <= {0, 1, 2}


def test_random_agents_with_same_seed_match() -> None:
    first = RandomAgent(seed=42)
    second = RandomAgent(seed=42)

    assert [first.select_action(None) for _ in range(50)] == [
        second.select_action(None) for _ in range(50)
    ]


def test_greedy_agent_requires_bound_env() -> None:
    with pytest.raises(RuntimeError):
        GreedyAgent().select_action(None)


def test_greedy_agent_select_action_with_env() -> None:
    env = EdgeCloudEnvironment(num_tasks=10)
    obs, _ = env.reset(seed=0)
    agent = GreedyAgent()
    agent.bind_env(env)

    action = agent.select_action(obs)
    assert agent.strategy_name == "glouton"
    assert type(action) is int
    assert action in {0, 1, 2}


def test_all_local_strategy_name() -> None:
    assert AllLocalAgent().strategy_name == "tout_local"