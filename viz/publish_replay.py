"""Publie les résultats de rejeux CSV (results/rejeu_lien/) sur MQTT (d6/results)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate import create_env
from scripts.mqtt_adapter import Clock, Publisher, task_id

TOPIC_RESULTS = "d6/results"
FILENAME_RE = re.compile(r"^replay_([^_]+)_(.+)_(\d+)\.csv$")
VALID_CIBLES = {"local", "edge", "cloud"}
FIXED_BASE_MS = int(datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "oui"}:
        return True
    if text in {"false", "0", "no", "non"}:
        return False
    raise ValueError(f"Booléen invalide : {value!r}")


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    num = float(text)
    if not math.isfinite(num):
        return None
    return num


def parse_replay_filename(path: Path) -> tuple[str, str, int]:
    """Extrait (agent, scenario, seed) depuis replay_<politique>_<scénario>_<graine>.csv."""
    match = FILENAME_RE.match(path.name)
    if not match:
        raise ValueError(
            f"Nom de fichier invalide (attendu replay_<politique>_<scénario>_<graine>.csv) : {path.name}"
        )
    agent, scenario, seed_str = match.groups()
    return agent, scenario, int(seed_str)


def row_to_result_message(
    row: dict[str, Any],
    *,
    agent: str,
    scenario: str,
    seed: int,
    ts: str,
    source: str = "real",
) -> dict[str, Any]:
    """Convertit une ligne CSV de rejeu en message conforme au contrat d6/results."""
    if source not in {"real", "sim"}:
        raise ValueError(f"Source invalide : {source!r} (attendu 'real' ou 'sim')")

    cible = str(row["cible"]).strip()
    if cible not in VALID_CIBLES:
        raise ValueError(f"Cible invalide : {cible!r}")

    prefix = "real" if source == "real" else "sim"
    suffix = "_cluster" if source == "real" else "_sim"

    delay_s = float(row[f"{prefix}_delay_s"])
    energy_j = float(row[f"{prefix}_energy_j"])
    deadline_missed = _parse_bool(row[f"{prefix}_deadline_missed"])
    reward = float(row[f"{prefix}_reward"])

    msg: dict[str, Any] = {
        "id": task_id(int(row["task_id"])),
        "timestamp": ts,
        "cible": cible,
        "agent": agent,
        "scenario": f"{scenario}{suffix}",
        "latence": round(delay_s * 1000.0, 3),
        "energie": round(energy_j, 6),
        "deadline_respectee": not deadline_missed,
        "reward": round(reward, 6),
        "seed": seed,
    }

    node_id = _optional_float(row.get("node_id"))
    if node_id is not None:
        msg["noeud"] = int(node_id)

    compute_s = _optional_float(row.get("compute_time_s"))
    if compute_s is not None:
        msg["temps_calcul"] = round(compute_s * 1000.0, 3)

    transfer_s = _optional_float(row.get("transfer_time_s"))
    if transfer_s is not None:
        msg["temps_transfert"] = round(transfer_s * 1000.0, 3)

    return msg


def _format_ms_iso(ms: int) -> str:
    dt = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ms % 1000:03d}Z"


def _reconstruct_creation_times(scenario: str, seed: int, count: int) -> list[float]:
    env = create_env(scenario, num_tasks=count, random_seed=seed)
    env.reset(seed=seed)
    times: list[float] = []
    for _ in range(count):
        if env.current_task is None:
            break
        times.append(float(env.current_task.creation_time))
        _, _, terminated, truncated, _ = env.step(0)
        if terminated or truncated:
            break
    return times


def publish_csv_files(
    csv_paths: Iterable[Path],
    *,
    host: str = "localhost",
    port: int = 1883,
    interval: float = 0.005,
    dry_run: bool = False,
    limit: int | None = None,
    source: str = "real",
    time_mode: str = "deterministic",
    publisher: Any | None = None,
) -> int:
    """Publie les lignes des CSV sur d6/results. Retourne le nombre de messages envoyés."""
    if time_mode not in {"wall", "deterministic"}:
        raise ValueError(
            f"time_mode invalide : {time_mode!r} (attendu 'deterministic' ou 'wall')"
        )

    clock = Clock()
    own_publisher = publisher is None
    pub = Publisher(host, port, dry_run=dry_run) if own_publisher else publisher
    sent = 0
    last_ms_by_tags: dict[tuple[str, str, str, int], int] = {}

    try:
        for csv_path in csv_paths:
            path = Path(csv_path)
            agent, scenario, seed = parse_replay_filename(path)
            with path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))

            creation_times: list[float] | None = None
            if time_mode == "deterministic" and rows:
                creation_times = _reconstruct_creation_times(scenario, seed, len(rows))

            for idx, row in enumerate(rows):
                if limit is not None and sent >= limit:
                    return sent
                if time_mode == "deterministic" and creation_times is not None:
                    cible = str(row["cible"]).strip()
                    tag_key = (agent, scenario, cible, seed)
                    ms = FIXED_BASE_MS + int(round(creation_times[idx] * 1000.0))
                    prev_ms = last_ms_by_tags.get(tag_key, -1)
                    if ms <= prev_ms:
                        ms = prev_ms + 1
                    last_ms_by_tags[tag_key] = ms
                    ts = _format_ms_iso(ms)
                else:
                    ts = clock.now()

                msg = row_to_result_message(
                    row,
                    agent=agent,
                    scenario=scenario,
                    seed=seed,
                    ts=ts,
                    source=source,
                )
                if dry_run and own_publisher:
                    print(json.dumps(msg, ensure_ascii=False))
                else:
                    pub.publish(TOPIC_RESULTS, msg)
                sent += 1
                if interval > 0 and not dry_run:
                    time.sleep(interval)
    finally:
        if own_publisher:
            pub.close()

    return sent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Publie des CSV de rejeu (replay_*.csv) vers MQTT d6/results."
    )
    parser.add_argument("csv_files", nargs="+", type=Path, help="Fichiers CSV de rejeu")
    parser.add_argument("--host", default="localhost", help="Hôte du broker MQTT")
    parser.add_argument("--port", type=int, default=1883, help="Port du broker MQTT")
    parser.add_argument(
        "--interval",
        type=float,
        default=0.005,
        help="Pause entre messages en secondes (défaut: 0.005)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Affiche les messages JSON sans se connecter au broker",
    )
    parser.add_argument("--limit", type=int, default=None, help="Nombre maximal de messages")
    parser.add_argument(
        "--source",
        choices=("real", "sim"),
        default="real",
        help="Source des métriques : real (_cluster) ou sim (_sim)",
    )
    parser.add_argument(
        "--time-mode",
        choices=("deterministic", "wall"),
        default="deterministic",
        help="Mode d'horodatage : deterministic (base fixe 2026-12-13T12:00:00Z + creation_time) ou wall",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        publish_csv_files(
            args.csv_files,
            host=args.host,
            port=args.port,
            interval=args.interval,
            dry_run=args.dry_run,
            limit=args.limit,
            source=args.source,
            time_mode=args.time_mode,
        )
    except Exception as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
