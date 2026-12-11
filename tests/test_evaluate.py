"""Tests du banc d'évaluation (evaluate.py)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from agents.heuristics import AllCloudAgent, AllLocalAgent, GreedyAgent, RandomAgent
from env.environment import EdgeCloudEnvironment
from evaluate import (
    COL_AGENT,
    COL_DEADLINE_MISS_RATE,
    COL_MEAN_DELAY,
    COL_MEAN_ENERGY,
    COL_NUM_TASKS,
    COL_PCT_CLOUD,
    COL_PCT_EDGE,
    COL_PCT_LOCAL,
    COL_SCENARIO,
    COL_SEED,
    COL_TOTAL_ENERGY,
    COL_TOTAL_REWARD,
    SCENARIOS,
    compare_agents,
    create_env,
    evaluate_agent,
    export_results,
    resolve_scenarios,
    run_episode,
)

EXPECTED_EPISODE_KEYS = {
    COL_SEED,
    COL_NUM_TASKS,
    COL_MEAN_DELAY,
    COL_MEAN_ENERGY,
    COL_TOTAL_ENERGY,
    COL_DEADLINE_MISS_RATE,
    COL_TOTAL_REWARD,
    COL_PCT_LOCAL,
    COL_PCT_EDGE,
    COL_PCT_CLOUD,
}


def test_run_episode_returns_all_expected_keys() -> None:
    env = EdgeCloudEnvironment(num_tasks=20)
    result = run_episode(AllLocalAgent(), env, seed=0)

    assert set(result.keys()) == EXPECTED_EPISODE_KEYS
    assert result[COL_SEED] == 0
    assert result[COL_NUM_TASKS] == 20


def test_same_seeds_produce_identical_metrics() -> None:
    agent = AllLocalAgent()
    first = run_episode(agent, EdgeCloudEnvironment(num_tasks=25), seed=7)
    second = run_episode(agent, EdgeCloudEnvironment(num_tasks=25), seed=7)

    assert first == second


def test_different_seeds_produce_different_metrics_for_all_local() -> None:
    agent = AllLocalAgent()
    first = run_episode(agent, EdgeCloudEnvironment(num_tasks=30), seed=1)
    second = run_episode(agent, EdgeCloudEnvironment(num_tasks=30), seed=2)

    assert first[COL_MEAN_DELAY] != second[COL_MEAN_DELAY]
    assert first[COL_TOTAL_ENERGY] != second[COL_TOTAL_ENERGY]
    assert first[COL_TOTAL_REWARD] != second[COL_TOTAL_REWARD]


def test_rates_and_action_percentages_bounds() -> None:
    env = EdgeCloudEnvironment(num_tasks=40)
    result = run_episode(RandomAgent(seed=123), env, seed=3)

    assert 0.0 <= result[COL_DEADLINE_MISS_RATE] <= 1.0
    total_pct = result[COL_PCT_LOCAL] + result[COL_PCT_EDGE] + result[COL_PCT_CLOUD]
    assert total_pct == pytest.approx(100.0)


def test_all_local_has_100_percent_local_actions() -> None:
    env = EdgeCloudEnvironment(num_tasks=30)
    result = run_episode(AllLocalAgent(), env, seed=0)

    assert result[COL_PCT_LOCAL] == pytest.approx(100.0)
    assert result[COL_PCT_EDGE] == pytest.approx(0.0)
    assert result[COL_PCT_CLOUD] == pytest.approx(0.0)


def test_export_results_creates_csv_files(tmp_path: Path) -> None:
    agents = {
        "tout_local": AllLocalAgent(),
        "tout_cloud": AllCloudAgent(),
        "aleatoire": RandomAgent(seed=123),
    }
    detailed, summary = compare_agents(
        agents=agents,
        scenario_name="charge_faible",
        seeds=[0, 1],
        num_tasks=15,
    )
    detail_path, summary_path = export_results(
        detailed_rows=detailed,
        summary_rows=summary,
        scenario_name="charge_faible",
        output_dir=tmp_path,
    )

    assert detail_path.exists()
    assert summary_path.exists()
    assert "charge_faible" in detail_path.name
    assert "charge_faible" in summary_path.name

    with detail_path.open("r", encoding="utf-8", newline="") as f:
        detail_rows = list(csv.DictReader(f))
    with summary_path.open("r", encoding="utf-8", newline="") as f:
        summary_rows = list(csv.DictReader(f))

    assert len(detail_rows) == 6
    assert len(summary_rows) == 3
    assert {row[COL_AGENT] for row in summary_rows} == {"tout_local", "tout_cloud", "aleatoire"}
    assert {row[COL_SCENARIO] for row in summary_rows} == {"charge_faible"}


@pytest.mark.parametrize(("scenario_name", "expected_rate"), list(SCENARIOS.items()))
def test_named_scenario_applies_arrival_rate(scenario_name: str, expected_rate: float) -> None:
    env = create_env(scenario_name=scenario_name, num_tasks=10, random_seed=0)
    assert env.task_generator.params["arrival_rate"] == expected_rate
    env.reset(seed=0)
    assert env.task_generator.params["arrival_rate"] == expected_rate


def test_unknown_scenario_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Scénario inconnu"):
        create_env(scenario_name="inexistant")
    with pytest.raises(ValueError, match="Scénario inconnu"):
        evaluate_agent(AllLocalAgent(), "tout_local", "inexistant", seeds=[0], num_tasks=10)
    with pytest.raises(ValueError, match="Scénario inconnu"):
        compare_agents({"tout_local": AllLocalAgent()}, "inexistant", seeds=[0], num_tasks=10)


def test_default_scenario_works_without_modifying_yaml() -> None:
    default_env = EdgeCloudEnvironment(num_tasks=10)
    env = create_env(scenario_name="defaut", num_tasks=10)
    assert env.task_generator.params["arrival_rate"] == default_env.task_generator.params["arrival_rate"]

    rows = evaluate_agent(AllLocalAgent(), "tout_local", "defaut", seeds=[0], num_tasks=10)
    assert len(rows) == 1
    assert rows[0][COL_SCENARIO] == "defaut"


@pytest.mark.parametrize(
    ("agent_factory", "agent_name"),
    [(AllCloudAgent, "tout_cloud"), (GreedyAgent, "glouton")],
)
def test_high_load_has_more_deadline_misses_than_low_load(agent_factory, agent_name: str) -> None:
    _, low_summary = compare_agents(
        agents={agent_name: agent_factory()},
        scenario_name="charge_faible",
        seeds=[0, 1, 2, 3, 4],
        num_tasks=200,
    )
    _, high_summary = compare_agents(
        agents={agent_name: agent_factory()},
        scenario_name="charge_elevee",
        seeds=[0, 1, 2, 3, 4],
        num_tasks=200,
    )
    assert (
        high_summary[0][f"{COL_DEADLINE_MISS_RATE}_mean"]
        > low_summary[0][f"{COL_DEADLINE_MISS_RATE}_mean"]
    )


def test_resolve_scenarios_tous_includes_charge_tres_elevee() -> None:
    assert "charge_tres_elevee" in SCENARIOS
    assert SCENARIOS["charge_tres_elevee"] == 15.0
    assert resolve_scenarios(["tous"]) == [
        "charge_faible",
        "charge_moyenne",
        "charge_elevee",
        "charge_tres_elevee",
    ]


def test_scenarios_single_source_matches_expected_rates() -> None:
    from scripts.calibrate import SCENARIOS as CALIBRATE_SCENARIOS

    expected = {
        "charge_faible": 2.0,
        "charge_moyenne": 5.0,
        "charge_elevee": 10.0,
        "charge_tres_elevee": 15.0,
    }
    assert SCENARIOS == expected
    assert CALIBRATE_SCENARIOS == expected
