"""Tests d'hygiène et de documentation (Phase 1)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_requirements_contains_matplotlib_and_lockfile_exists() -> None:
    reqs = (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert "matplotlib" in [line.strip() for line in reqs]
    lock_file = ROOT_DIR / "requirements-lock.txt"
    assert lock_file.exists() and len(lock_file.read_text(encoding="utf-8").splitlines()) > 5


def test_docs_reward_versions_and_environment_updated() -> None:
    reward_doc = (ROOT_DIR / "docs" / "reward_versions.md").read_text(encoding="utf-8")
    assert "v3" in reward_doc and "À COMPLÉTER" in reward_doc

    env_doc = (ROOT_DIR / "docs" / "environment.md").read_text(encoding="utf-8")
    assert "charge_tres_elevee" in env_doc


def test_nodered_credentials_example_and_gitignore() -> None:
    example_path = ROOT_DIR / "infra" / "nodered" / "flows_cred.example.json"
    data = json.loads(example_path.read_text(encoding="utf-8"))
    assert "d6broker00001" in data

    result = subprocess.run(
        ["git", "check-ignore", "infra/nodered/flows_cred.json"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
