"""Tests pour viz/publish_replay.py (sans broker ni réseau)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from viz.publish_replay import main, publish_csv_files

CSV_HEADER = [
    "task_id",
    "cible",
    "node_id",
    "sim_delay_s",
    "real_delay_s",
    "wait_time_s",
    "compute_time_s",
    "transfer_time_s",
    "send_lag_s",
    "sim_energy_j",
    "real_energy_j",
    "energy_source",
    "sim_deadline_missed",
    "real_deadline_missed",
    "sim_reward",
    "real_reward",
]


class FakePublisher:
    def __init__(self) -> None:
        self.published: list[tuple[str, dict]] = []

    def publish(self, topic: str, payload: dict) -> None:
        self.published.append((topic, payload))

    def close(self) -> None:
        pass


def _write_sample_csv(path: Path) -> Path:
    rows = [
        [0, "local", 0, 0.25, 0.30, 0.01, 0.29, 0.0, 0.001, 0.5, 0.6, "est", False, True, -0.3, -0.8],
        [1, "edge", 1, 0.12, 0.15, 0.02, 0.08, 0.05, 0.002, 0.2, 0.25, "est", False, False, -0.15, -0.2],
        [2, "cloud", 3, 0.40, 0.55, 0.05, 0.10, 0.40, 0.003, 0.3, 0.35, "est", True, True, -1.1, -1.4],
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        writer.writerows(rows)
    return path


def test_publish_one_message_per_row_and_contract_fields(tmp_path: Path) -> None:
    csv_path = _write_sample_csv(tmp_path / "replay_DQN_charge_elevee_lien_100.csv")
    pub = FakePublisher()

    count = publish_csv_files([csv_path], interval=0.0, publisher=pub)

    assert count == 3
    assert len(pub.published) == 3

    timestamps = []
    for topic, msg in pub.published:
        assert topic == "d6/results"
        assert isinstance(msg["id"], str) and msg["id"].startswith("t-")
        assert msg["cible"] in {"local", "edge", "cloud"}
        assert msg["agent"] == "DQN"
        assert msg["scenario"] == "charge_elevee_lien_cluster"
        assert isinstance(msg["latence"], float) and math.isfinite(msg["latence"])
        assert isinstance(msg["energie"], float) and math.isfinite(msg["energie"])
        assert isinstance(msg["reward"], float) and math.isfinite(msg["reward"])
        assert isinstance(msg["deadline_respectee"], bool)
        assert msg["seed"] == 100
        timestamps.append(msg["timestamp"])

    # Latence en ms et inversion de real_deadline_missed
    assert pub.published[0][1]["latence"] == 300.0
    assert pub.published[0][1]["deadline_respectee"] is False
    assert pub.published[1][1]["latence"] == 150.0
    assert pub.published[1][1]["deadline_respectee"] is True

    # Horodatages strictement croissants
    assert timestamps == sorted(timestamps)
    assert len(set(timestamps)) == len(timestamps)


def test_publish_source_sim_suffix_and_values(tmp_path: Path) -> None:
    csv_path = _write_sample_csv(tmp_path / "replay_PPO_charge_tres_elevee_lien_101.csv")
    pub = FakePublisher()

    count = publish_csv_files([csv_path], interval=0.0, source="sim", publisher=pub)

    assert count == 3
    first = pub.published[0][1]
    assert first["agent"] == "PPO"
    assert first["scenario"] == "charge_tres_elevee_lien_sim"
    assert first["latence"] == 250.0
    assert first["energie"] == 0.5
    assert first["deadline_respectee"] is True
    assert first["reward"] == -0.3
    assert first["seed"] == 101


def test_dry_run_never_prints_password(tmp_path: Path, monkeypatch, capsys) -> None:
    csv_path = _write_sample_csv(tmp_path / "replay_glouton_charge_elevee_lien_100.csv")
    monkeypatch.setenv("MQTT_USER", "d6_test_user")
    monkeypatch.setenv("MQTT_PASSWORD", "SUPER_SECRET_PASSWORD_123")

    rc = main([str(csv_path), "--dry-run", "--limit", "2"])

    assert rc == 0
    captured = capsys.readouterr()
    assert "SUPER_SECRET_PASSWORD_123" not in captured.out
    assert "SUPER_SECRET_PASSWORD_123" not in captured.err
    assert len(captured.out.strip().splitlines()) == 2


def test_time_mode_deterministic_is_idempotent_and_unique(tmp_path: Path) -> None:
    csv_path = _write_sample_csv(tmp_path / "replay_DQN_charge_elevee_lien_100.csv")
    pub1 = FakePublisher()
    pub2 = FakePublisher()

    count1 = publish_csv_files([csv_path], interval=0.0, time_mode="deterministic", publisher=pub1)
    count2 = publish_csv_files([csv_path], interval=0.0, time_mode="deterministic", publisher=pub2)

    assert count1 == 3
    assert count2 == 3
    assert pub1.published == pub2.published
    timestamps = [msg["timestamp"] for _, msg in pub1.published]
    assert timestamps[0].startswith("2026-12-13T12:00:")
    assert len(set(timestamps)) == len(timestamps)

