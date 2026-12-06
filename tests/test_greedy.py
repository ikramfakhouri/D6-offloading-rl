"""Tests unitaires et d'intégration de GreedyAgent."""

from __future__ import annotations

import pytest

from agents.heuristics import CLOUD, EDGE, LOCAL, GreedyAgent
from env.environment import EdgeCloudEnvironment
from env.task import Task
from evaluate import evaluate_agent


def test_greedy_raises_without_bound_env() -> None:
    agent = GreedyAgent()
    with pytest.raises(RuntimeError, match="bind_env"):
        agent.select_action(None)
    with pytest.raises(RuntimeError, match="bind_env"):
        agent.evaluate_destination(Task.generate(0, 1.0, 1.0, 5.0))


def test_greedy_raises_when_current_task_is_none() -> None:
    env = EdgeCloudEnvironment(num_tasks=5)
    agent = GreedyAgent()
    agent.bind_env(env)

    with pytest.raises(RuntimeError, match="reset"):
        agent.select_action(None)


def test_greedy_returns_valid_native_int_after_reset() -> None:
    env = EdgeCloudEnvironment(num_tasks=10)
    obs, _ = env.reset(seed=0)
    agent = GreedyAgent()
    agent.bind_env(env)

    action = agent.select_action(obs)
    assert type(action) is int
    assert action in {LOCAL, EDGE, CLOUD}


@pytest.mark.parametrize(
    ("data_size", "cpu_cycles", "expected_action"),
    [
        (15.0, 0.1, LOCAL),   # petite charge CPU + grosses données -> local
        (10.0, 2.0, EDGE),    # tâche intermédiaire -> edge
        (0.5, 10.0, CLOUD),   # gros calcul + petites données -> cloud
    ],
)
def test_greedy_selects_expected_destination_on_handcrafted_tasks(
    data_size: float,
    cpu_cycles: float,
    expected_action: int,
) -> None:
    env = EdgeCloudEnvironment(num_tasks=10)
    obs, _ = env.reset(seed=0)
    agent = GreedyAgent()
    agent.bind_env(env)

    env.current_task = Task.generate(
        task_id=99,
        data_size=data_size,
        cpu_cycles=cpu_cycles,
        deadline=5.0,
    )
    assert agent.select_action(obs) == expected_action


def test_greedy_uses_least_loaded_edge_node() -> None:
    env = EdgeCloudEnvironment(num_tasks=10)
    env.reset(seed=0)
    env.edges[0].current_load = 0.8
    env.edges[1].current_load = 0.0

    task = Task.generate(task_id=1, data_size=10.0, cpu_cycles=2.0, deadline=5.0)
    agent = GreedyAgent()
    agent.bind_env(env)

    delays = agent.evaluate_destination(task)
    assert delays[EDGE] == pytest.approx(env.edges[1].estimate_execution_time(task))


def test_greedy_select_action_does_not_modify_node_loads() -> None:
    env = EdgeCloudEnvironment(num_tasks=10)
    obs, _ = env.reset(seed=0)
    agent = GreedyAgent()
    agent.bind_env(env)

    loads_before = [node.current_load for node in env._all_nodes]
    for _ in range(5):
        agent.select_action(obs)
    loads_after = [node.current_load for node in env._all_nodes]

    assert loads_after == loads_before


def test_greedy_is_reproducible_via_evaluate() -> None:
    first = evaluate_agent(
        agent=GreedyAgent(),
        agent_name="glouton",
        scenario_name="charge_moyenne",
        seeds=[0, 1, 2],
        num_tasks=25,
    )
    second = evaluate_agent(
        agent=GreedyAgent(),
        agent_name="glouton",
        scenario_name="charge_moyenne",
        seeds=[0, 1, 2],
        num_tasks=25,
    )
    assert first == second
