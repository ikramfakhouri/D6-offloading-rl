"""Tests du banc d'évaluation (evaluate.py)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from agents.heuristics import AllCloudAgent, AllLocalAgent, RandomAgent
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
    compare_agents,
    export_results,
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
        scenario_name="test_scenario",
        seeds=[0, 1],
        num_tasks=15,
    )
    detail_path, summary_path = export_results(
        detailed_rows=detailed,
        summary_rows=summary,
        scenario_name="test_scenario",
        output_dir=tmp_path,
    )

    assert detail_path.exists()
    assert summary_path.exists()
    assert "test_scenario" in detail_path.name
    assert "test_scenario" in summary_path.name

    with detail_path.open("r", encoding="utf-8", newline="") as f:
        detail_rows = list(csv.DictReader(f))
    with summary_path.open("r", encoding="utf-8", newline="") as f:
        summary_rows = list(csv.DictReader(f))

    assert len(detail_rows) == 6
    assert len(summary_rows) == 3
    assert {row[COL_AGENT] for row in summary_rows} == {"tout_local", "tout_cloud", "aleatoire"}
    assert {row[COL_SCENARIO] for row in summary_rows} == {"test_scenario"}
