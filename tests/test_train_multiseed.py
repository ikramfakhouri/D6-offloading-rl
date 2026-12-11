"""Tests unitaires de train_multiseed.py."""

from __future__ import annotations

import pytest

from train_multiseed import summarize_multiseed


def test_summarize_multiseed_computes_mean_and_std() -> None:
    rows = [
        {
            "algo": "DQN",
            "scenario": "charge_elevee",
            "train_seed": 2001,
            "rl_reward": -400.0,
            "rl_miss_rate": 0.20,
            "diff_vs_glouton": 20.0,
            "diff_vs_anticipatif": -10.0,
        },
        {
            "algo": "DQN",
            "scenario": "charge_elevee",
            "train_seed": 2002,
            "rl_reward": -420.0,
            "rl_miss_rate": 0.24,
            "diff_vs_glouton": 10.0,
            "diff_vs_anticipatif": -20.0,
        },
    ]
    summary = summarize_multiseed(rows)
    assert len(summary) == 1
    s = summary[0]
    assert s["n_train_seeds"] == 2
    assert s["reward_mean"] == pytest.approx(-410.0)
    assert s["reward_std"] > 0.0
    assert s["diff_vs_glouton_mean"] == pytest.approx(15.0)
    assert s["diff_vs_anticipatif_mean"] == pytest.approx(-15.0)
