"""Tests unitaires et test de parité du service de décision (sans broker)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from agents.rl_agents import DQNAgent
from env.environment import ACTIONS, EdgeCloudEnvironment
from env.experiment_config import ExperimentConfig
from scripts.mqtt_adapter import build_task_message
from service.decision_service import DecisionService

DEST_TO_ACTION = {label: code for code, label in ACTIONS.items()}
BASE_UTC = datetime(2026, 12, 8, 10, 0, 0, tzinfo=timezone.utc)


def _iso_from_sim_time(seconds: float) -> str:
    dt = BASE_UTC + timedelta(seconds=seconds)
    return dt.isoformat().replace("+00:00", "Z")


def _train_tiny_dqn_model(tmp_path: Path, seed: int = 0) -> Path:
    env = ExperimentConfig.from_yaml("charge_elevee").make_env(random_seed=seed)
    env.num_tasks = 30
    env.reset(seed=seed)
    agent = DQNAgent(
        env=env,
        seed=seed,
        learning_starts=40,
        batch_size=16,
        train_freq=4,
        target_update_interval=40,
        buffer_size=300,
    )
    agent.train(timesteps=200)
    model_path = tmp_path / "dqn_parity.zip"
    agent.save_model(model_path)
    return model_path


def _sample_task_msg(
    task_id: str = "t-000001",
    timestamp: str = "2026-12-08T10:00:00.000Z",
    taille: float = 8.0,
    complexite: float = 2.0,
    echeance: float = 1000.0,
    priorite: int = 2,
    scenario: str = "charge_elevee",
    seed: int = 0,
    creation_time: float | None = None,
) -> dict:
    msg = {
        "id": task_id,
        "timestamp": timestamp,
        "taille": taille,
        "complexite": complexite,
        "echeance": echeance,
        "priorite": priorite,
        "scenario": scenario,
        "seed": seed,
    }
    if creation_time is not None:
        msg["creation_time"] = creation_time
    return msg


def test_parity_with_edge_cloud_environment(tmp_path: Path) -> None:
    model_path = _train_tiny_dqn_model(tmp_path, seed=0)
    service = DecisionService(model_path=model_path, agent_type="DQN")

    env = ExperimentConfig.from_yaml("charge_elevee").make_env(random_seed=0)
    env.num_tasks = 30
    env_obs, _ = env.reset(seed=0)

    # Le modèle rechargé dans le service doit prédire exactement comme env
    # même si l'horodatage réel (timestamp) reste fixe ou décorrélé du temps simulé.
    done = False
    step_idx = 0
    while not done:
        task = env.current_task
        wall_ts = _iso_from_sim_time(step_idx * 0.02)
        msg = build_task_message(task, scenario="charge_elevee", seed=0, ts=wall_ts)
        assert "creation_time" in msg

        # scripts/mqtt_adapter.py arrondit taille/complexite (3 déc.) et echeance (0.1 ms)
        # d'où un écart de troncature <= ~1.25e-4 sur les 3 premières features normalisées.
        decision = service.decide(msg)
        assert service.last_observation is not None
        assert np.allclose(service.last_observation, env_obs, atol=2e-4)

        action = DEST_TO_ACTION[decision["cible"]]
        expected_action = service.agent.select_action(env_obs)
        assert action == expected_action

        env_obs, _, done, _, _ = env.step(action)
        step_idx += 1

    assert step_idx == 30


def test_build_observation_shape_dtype_and_clipping(tmp_path: Path) -> None:
    model_path = _train_tiny_dqn_model(tmp_path, seed=1)
    service = DecisionService(model_path=model_path, agent_type="DQN")

    obs = service.build_observation(
        _sample_task_msg(taille=100.0, complexite=50.0, echeance=10000.0, priorite=3)
    )
    assert obs.shape == (8,)
    assert obs.dtype == np.float32
    assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
    assert np.allclose(obs[:4], [1.0, 1.0, 1.0, 1.0])


def test_decide_returns_valid_contract_payload(tmp_path: Path) -> None:
    model_path = _train_tiny_dqn_model(tmp_path, seed=2)
    service = DecisionService(model_path=model_path, agent_type="DQN")

    decision = service.decide(_sample_task_msg())
    assert set(decision.keys()) == {"id", "timestamp", "cible", "agent"}
    assert decision["id"] == "t-000001"
    assert decision["cible"] in {"local", "edge", "cloud"}
    assert decision["agent"] == "DQN"


@pytest.mark.parametrize(
    "bad_msg",
    [
        {"id": "t-1", "timestamp": "2026-12-08T10:00:00Z"},  # champs manquants
        _sample_task_msg(priorite=4),                       # priorité hors 1..3
        _sample_task_msg(priorite=0),                       # priorité hors 1..3
        _sample_task_msg(taille=-1.0),                      # taille négative
        _sample_task_msg(echeance=0.0),                     # échéance non positive
        _sample_task_msg(timestamp="pas-une-date"),         # horodatage invalide
    ],
)
def test_invalid_message_raises_value_error(tmp_path: Path, bad_msg: dict) -> None:
    model_path = _train_tiny_dqn_model(tmp_path, seed=3)
    service = DecisionService(model_path=model_path, agent_type="DQN")

    with pytest.raises(ValueError):
        service.decide(bad_msg)


def test_estimated_load_increases_and_decays_with_time(tmp_path: Path) -> None:
    model_path = _train_tiny_dqn_model(tmp_path, seed=4)
    service = DecisionService(model_path=model_path, agent_type="DQN")

    decision = service.decide(
        _sample_task_msg(
            id_ := "t-000001",
            timestamp="2026-12-08T10:00:00.000Z",
            complexite=2.0,
        )
    )
    loads_after_first = [n.current_load for n in service._all_nodes]
    assert max(loads_after_first) > 0.0
    assert decision["id"] == id_

    # Après un long délai (20 s), la charge doit avoir décru fortement avant la tâche suivante
    # (on choisit une tâche minuscule pour que l'ajout reste très faible devant la décroissance)
    service.decide(
        _sample_task_msg(
            task_id="t-000002",
            timestamp="2026-12-08T10:00:20.000Z",
            complexite=0.001,
        )
    )
    loads_after_delay = [n.current_load for n in service._all_nodes]
    assert max(loads_after_delay) < max(loads_after_first)


def test_reset_state_clears_loads(tmp_path: Path) -> None:
    model_path = _train_tiny_dqn_model(tmp_path, seed=5)
    service = DecisionService(model_path=model_path, agent_type="DQN")

    service.decide(_sample_task_msg(complexite=2.0))
    assert sum(n.current_load for n in service._all_nodes) > 0.0

    service.reset_state()
    assert sum(n.current_load for n in service._all_nodes) == 0.0
    assert service._last_timestamp is None


def test_decisions_are_reproducible_for_same_sequence(tmp_path: Path) -> None:
    model_path = _train_tiny_dqn_model(tmp_path, seed=6)
    sequence = [
        _sample_task_msg(
            task_id=f"t-{i:06d}",
            timestamp=_iso_from_sim_time(i * 0.2),
            taille=1.0 + i * 2.0,
            complexite=0.5 + (i % 4),
            echeance=800.0 + i * 100.0,
            priorite=(i % 3) + 1,
        )
        for i in range(6)
    ]

    first_service = DecisionService(model_path=model_path, agent_type="DQN")
    second_service = DecisionService(model_path=model_path, agent_type="DQN")

    first_cibles = [first_service.decide(m)["cible"] for m in sequence]
    second_cibles = [second_service.decide(m)["cible"] for m in sequence]
    assert first_cibles == second_cibles


def test_decisions_are_independent_of_wall_timestamps_when_creation_time_is_present(
    tmp_path: Path,
) -> None:
    model_path = _train_tiny_dqn_model(tmp_path, seed=7)
    base_tasks = [
        {
            "task_id": f"t-{i:06d}",
            "taille": 1.0 + i * 2.5,
            "complexite": 0.4 + (i % 4) * 0.9,
            "echeance": 700.0 + i * 150.0,
            "priorite": (i % 3) + 1,
            "creation_time": i * 0.15,
        }
        for i in range(10)
    ]

    fast_clock_msgs = [
        _sample_task_msg(**t, timestamp=_iso_from_sim_time(idx * 0.02))
        for idx, t in enumerate(base_tasks)
    ]
    slow_clock_msgs = [
        _sample_task_msg(**t, timestamp=_iso_from_sim_time(idx * 45.0))
        for idx, t in enumerate(base_tasks)
    ]

    svc_fast = DecisionService(model_path=model_path, agent_type="DQN")
    svc_slow = DecisionService(model_path=model_path, agent_type="DQN")

    fast_decisions, slow_decisions = [], []
    for m_fast, m_slow in zip(fast_clock_msgs, slow_clock_msgs):
        fast_decisions.append(svc_fast.decide(m_fast)["cible"])
        slow_decisions.append(svc_slow.decide(m_slow)["cible"])
        assert np.allclose(svc_fast.last_observation, svc_slow.last_observation)

    assert fast_decisions == slow_decisions


def test_backward_creation_time_resets_state_and_invalid_creation_time_raises(
    tmp_path: Path,
) -> None:
    model_path = _train_tiny_dqn_model(tmp_path, seed=8)
    service = DecisionService(model_path=model_path, agent_type="DQN")

    service.decide(_sample_task_msg(task_id="t-1", creation_time=5.0, complexite=2.0))
    assert sum(n.current_load for n in service._all_nodes) > 0.0

    # Un creation_time qui recule réinitialise proprement les charges avant d'évaluer la tâche
    service.decide(_sample_task_msg(task_id="t-2", creation_time=0.5, complexite=1.0))
    assert service.last_observation is not None
    assert np.allclose(service.last_observation[4:], 0.0)

    with pytest.raises(ValueError):
        service.decide(_sample_task_msg(task_id="t-3", creation_time=-0.1))
