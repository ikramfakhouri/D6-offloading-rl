"""Compare des CSV de rejeu (replay_<policy>_<scenario>_<seed>.csv) sans cluster."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Any

import numpy as np

BOOTSTRAP_SEED = 0
N_BOOTSTRAP = 10_000
FILENAME_RE = re.compile(r"^replay_([^_]+)_(.+)_(\d+)\.csv$")


def _parse_meta(path: Path) -> tuple[str, str, int]:
    m = FILENAME_RE.match(path.name)
    if m:
        return m.group(1), m.group(2), int(m.group(3))
    return path.stem, "unknown", 0


def _paired_bootstrap(cand: dict[int, float], ref: dict[int, float]) -> dict[str, Any]:
    seeds = sorted(set(cand) & set(ref))
    diffs = np.array([cand[s] - ref[s] for s in seeds], dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, len(diffs), size=(N_BOOTSTRAP, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return {
        "n": len(diffs),
        "mean": float(diffs.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "wins": int((diffs > 0).sum()),
    }


def summarize_replay_files(paths: list[Path]) -> None:
    by_policy: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for p in paths:
        policy, _, seed = _parse_meta(p)
        with p.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        by_policy.setdefault(policy, {})[seed] = rows

    print("=== Résumé par politique ===")
    for policy, seeds_map in by_policy.items():
        sim_rews = [sum(float(r["sim_reward"]) for r in rows) for rows in seeds_map.values()]
        real_rews = [sum(float(r["real_reward"]) for r in rows) for rows in seeds_map.values()]
        sim_miss = [100.0 * np.mean([r["sim_deadline_missed"] == "True" for r in rows]) for rows in seeds_map.values()]
        real_miss = [100.0 * np.mean([r["real_deadline_missed"] == "True" for r in rows]) for rows in seeds_map.values()]
        all_rows = [r for rows in seeds_map.values() for r in rows]
        lags = [float(r["send_lag_s"]) for r in all_rows if "send_lag_s" in r]
        waits = [float(r["wait_time_s"]) for r in all_rows if r.get("wait_time_s") not in (None, "", "nan")]
        print(
            f"\n[{policy}] ({len(seeds_map)} graine(s)) | "
            f"reward sim={np.mean(sim_rews):.1f} real={np.mean(real_rews):.1f} | "
            f"miss sim={np.mean(sim_miss):.1f}% real={np.mean(real_miss):.1f}% | "
            f"wait={np.mean(waits) if waits else float('nan'):.3f}s | "
            f"lag mean={np.mean(lags)*1000 if lags else 0.0:.2f}ms max={np.max(lags)*1000 if lags else 0.0:.2f}ms"
        )
        for dest in ("local", "edge", "cloud"):
            sub = [r for r in all_rows if r["cible"] == dest]
            if not sub:
                continue
            sd = float(np.mean([float(r["sim_delay_s"]) for r in sub]))
            rd = float(np.mean([float(r["real_delay_s"]) for r in sub]))
            tx = float(np.mean([float(r["transfer_time_s"]) for r in sub]))
            print(f"  {dest:5s} (n={len(sub):4d}): sim_delay={sd:.3f}s real_delay={rd:.3f}s ratio={rd/sd if sd else float('nan'):.2f} tx={tx:.3f}s")

    if "glouton" in by_policy:
        glo_real = {s: sum(float(r["real_reward"]) for r in rows) for s, rows in by_policy["glouton"].items()}
        glo_sim = {s: sum(float(r["sim_reward"]) for r in rows) for s, rows in by_policy["glouton"].items()}
        for rl in ("DQN", "PPO"):
            if rl not in by_policy:
                continue
            rl_real = {s: sum(float(r["real_reward"]) for r in rows) for s, rows in by_policy[rl].items()}
            rl_sim = {s: sum(float(r["sim_reward"]) for r in rows) for s, rows in by_policy[rl].items()}
            if len(set(rl_real) & set(glo_real)) >= 2:
                pr = _paired_bootstrap(rl_real, glo_real)
                ps = _paired_bootstrap(rl_sim, glo_sim)
                print(
                    f"\nApparié {rl} - glouton (n={pr['n']}): "
                    f"RÉEL={pr['mean']:+.1f} [{pr['ci_low']:+.1f};{pr['ci_high']:+.1f}] ({pr['wins']}/{pr['n']}) | "
                    f"SIM={ps['mean']:+.1f} [{ps['ci_low']:+.1f};{ps['ci_high']:+.1f}] ({ps['wins']}/{ps['n']})"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare des CSV de rejeu cluster.")
    parser.add_argument("files", nargs="+", type=Path, help="Fichiers replay_*.csv à analyser.")
    args = parser.parse_args()
    summarize_replay_files(args.files)


if __name__ == "__main__":
    main()
