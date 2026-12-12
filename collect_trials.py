"""Tableau jame3 des essais DQN : résultats + hyperparamètres (snapshot du YAML courant)."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
YAML_PATH = ROOT / "configs" / "dqn.yaml"
PARAMS_CSV = RESULTS / "trials_params.csv"
TABLE_CSV = RESULTS / "trials_table.csv"
PARAM_KEYS = ["gamma", "learning_rate", "target_update_interval", "exploration_fraction"]
PATTERN = re.compile(r"evaluation_summary_(?P<scenario>charge_\w+?)_s(?P<seed>\d+)\.csv")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def snapshot_params() -> None:
    """Enregistre les hyperparamètres du YAML courant pour les seeds sans snapshot."""
    cfg = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))
    known = {r["seed"] for r in read_csv(PARAMS_CSV)}
    rows = read_csv(PARAMS_CSV)
    for path in sorted(RESULTS.glob("evaluation_summary_*_s*.csv")):
        m = PATTERN.fullmatch(path.name)
        if m and m["seed"] not in known:
            rows.append({"seed": m["seed"], **{k: cfg[k] for k in PARAM_KEYS}})
            known.add(m["seed"])
    write_csv(PARAMS_CSV, rows)


def build_table() -> list[dict[str, object]]:
    params = {r["seed"]: r for r in read_csv(PARAMS_CSV)}
    table = []
    for path in sorted(RESULTS.glob("evaluation_summary_*_s*.csv")):
        m = PATTERN.fullmatch(path.name)
        if not m:
            continue
        rows = {r["agent"]: r for r in read_csv(path)}
        if "DQN" not in rows or "glouton" not in rows:
            continue
        dqn, glo = rows["DQN"], rows["glouton"]
        d_rew, g_rew = float(dqn["total_reward_mean"]), float(glo["total_reward_mean"])
        d_miss, g_miss = float(dqn["deadline_miss_rate_mean"]), float(glo["deadline_miss_rate_mean"])
        p = params.get(m["seed"], {})
        table.append({
            "scenario": m["scenario"], "seed": m["seed"],
            **{k: p.get(k, "?") for k in PARAM_KEYS},
            "dqn_reward": round(d_rew, 1), "glouton_reward": round(g_rew, 1),
            "diff": round(d_rew - g_rew, 1),
            "dqn_miss_pct": round(d_miss * 100, 1), "glouton_miss_pct": round(g_miss * 100, 1),
            "bat_glouton": "oui" if d_rew > g_rew and d_miss < g_miss else "non",
        })
    return table


def main() -> None:
    snapshot_params()
    table = build_table()
    write_csv(TABLE_CSV, table)
    header = ["scenario", "seed", *PARAM_KEYS, "dqn_reward", "glouton_reward", "diff",
              "dqn_miss_pct", "glouton_miss_pct", "bat_glouton"]
    print(" | ".join(header))
    for r in table:
        print(" | ".join(str(r[h]) for h in header))
    print(f"\nTableau : {TABLE_CSV}")


if __name__ == "__main__":
    main()