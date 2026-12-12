"""Tests du rejeu cluster (mode --dry-run sans Docker) et de worker_realistic.yaml."""

from __future__ import annotations

import csv
from pathlib import Path

import yaml

from cluster.replay import replay_episode

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_worker_realistic_yaml_is_valid() -> None:
    docs = list(yaml.safe_load_all((ROOT_DIR / "cluster" / "worker_realistic.yaml").read_text(encoding="utf-8")))
    assert len(docs) == 3
    assert docs[0]["kind"] == "ConfigMap"
    assert "task_q" in docs[0]["data"]["server.py"]
    assert "LOAD_DECAY_RATE" in docs[0]["data"]["server.py"]


def test_replay_dry_run_creates_expected_csv(tmp_path: Path) -> None:
    out_path = replay_episode(
        policy="glouton",
        scenario="charge_moyenne",
        seed=100,
        num_tasks=10,
        dry_run=True,
        output_dir=tmp_path,
    )
    assert out_path.exists()
    assert out_path.name == "replay_glouton_charge_moyenne_100.csv"
    with out_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10
    assert {"sim_delay_s", "real_delay_s", "sim_reward", "real_reward"} <= set(rows[0].keys())
