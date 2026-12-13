"""Tests de la boucle ouverte dans cluster/replay.py (sans cluster)."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import cluster.replay as replay_mod


def test_open_loop_sends_without_waiting_for_previous_task(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(replay_mod, "_container_ip", lambda name, network="k3d-d6": "127.0.0.1")

    def fake_send(ip: str, size_mbit: float, cycles: float, task_id: str = "task"):
        time.sleep(0.3)
        return 0.3, {"wait_ms": 0.0, "compute_ms": 250.0, "server_ms": 250.0}

    monkeypatch.setattr(replay_mod, "_send_to_cluster", fake_send)

    t_start = time.monotonic()
    out = replay_mod.replay_episode(
        policy="tout_cloud",
        scenario="charge_elevee",
        seed=100,
        num_tasks=10,
        time_scale=2.0,
        open_loop=True,
        output_dir=tmp_path,
    )
    elapsed = time.monotonic() - t_start
    # En boucle ouverte, 10 tâches (~0.5 s d'arrivée à time_scale=2) + 0.3 s service << 10 * 0.3 s
    assert elapsed < 1.8

    with out.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["task_id"]) for r in rows] == list(range(10))
    assert all(float(r["send_lag_s"]) < 0.05 for r in rows)
    assert float(rows[0]["transfer_time_s"]) > 0.0


def test_closed_loop_and_open_loop_produce_identical_decisions(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(replay_mod, "_container_ip", lambda name, network="k3d-d6": "127.0.0.1")
    monkeypatch.setattr(replay_mod, "_send_to_cluster", lambda ip, s, c, task_id="t": 0.01)

    open_csv = replay_mod.replay_episode(
        policy="glouton",
        scenario="charge_moyenne",
        seed=100,
        num_tasks=12,
        time_scale=100.0,
        open_loop=True,
        output_dir=tmp_path / "open",
    )
    closed_csv = replay_mod.replay_episode(
        policy="glouton",
        scenario="charge_moyenne",
        seed=100,
        num_tasks=12,
        time_scale=100.0,
        open_loop=False,
        output_dir=tmp_path / "closed",
    )

    with open_csv.open("r", encoding="utf-8", newline="") as f:
        open_rows = list(csv.DictReader(f))
    with closed_csv.open("r", encoding="utf-8", newline="") as f:
        closed_rows = list(csv.DictReader(f))

    assert [r["cible"] for r in open_rows] == [r["cible"] for r in closed_rows]
    assert [int(r["task_id"]) for r in open_rows] == list(range(12))
