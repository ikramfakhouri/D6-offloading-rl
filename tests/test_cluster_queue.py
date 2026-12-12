"""Tests A à G : files FIFO, congestion P1, décroissance, capacités, MQTT et parité."""

from __future__ import annotations

import concurrent.futures
import math
from pathlib import Path

import numpy as np
import pytest

from agents.rl_agents import DQNAgent
from cluster.node_worker import NodeQueue
from env.environment import EdgeCloudEnvironment
from env.nodes import LocalNode
from env.task import Task
from scripts.mqtt_adapter import build_task_message
from service.decision_service import DecisionService


def test_a_single_task_on_idle_edge() -> None:
    edge = NodeQueue("edge-0", "edge", cpu_capacity=8.0, simulate_sleep=False)
    try:
        rec = edge.submit(cycles=2.0, task_id="t-0")
        assert rec.task_id == "t-0"
        assert rec.load_before == pytest.approx(0.0)
        assert rec.compute_time_s == pytest.approx(2.0 / 8.0)
        assert rec.load_after == pytest.approx(2.0 / 8.0)
    finally:
        edge.close()


def test_b_multiple_concurrent_tasks_queue_and_congest() -> None:
    edge = NodeQueue("edge-0", "edge", cpu_capacity=8.0, time_scale=50.0, simulate_sleep=True)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(edge.submit, 2.0, f"t-{i}") for i in range(4)]
            recs = [f.result(timeout=5.0) for f in futs]

        # Au moins une tâche a attendu en file et la charge a augmenté
        assert max(r.load_after for r in recs) > recs[0].load_before
        assert any(r.wait_time_s > 0.0 for r in recs)
        assert len(recs) == 4
    finally:
        edge.close()


def test_c_independent_nodes() -> None:
    edge1 = NodeQueue("edge-0", "edge", cpu_capacity=8.0, simulate_sleep=False)
    edge2 = NodeQueue("edge-1", "edge", cpu_capacity=8.0, simulate_sleep=False)
    cloud = NodeQueue("cloud-0", "cloud", cpu_capacity=30.0, simulate_sleep=False)
    try:
        edge1.submit(4.0, "t-1")
        assert edge1.get_load() > 0.0
        assert edge2.get_load() == pytest.approx(0.0)
        assert cloud.get_load() == pytest.approx(0.0)
    finally:
        edge1.close()
        edge2.close()
        cloud.close()


def test_d_load_decay_matches_p1() -> None:
    edge = NodeQueue("edge-0", "edge", cpu_capacity=8.0, load_decay_rate=0.5, simulate_sleep=False)
    try:
        edge.submit(4.0, "t-1")
        initial = edge.get_load()
        after = edge.advance_time(2.0)
        assert after == pytest.approx(initial * math.exp(-0.5 * 2.0), rel=1e-6)
    finally:
        edge.close()


def test_e_capacity_comparison_local_edge_cloud() -> None:
    local = NodeQueue("local-0", "local", cpu_capacity=2.0, simulate_sleep=False)
    edge = NodeQueue("edge-0", "edge", cpu_capacity=8.0, simulate_sleep=False)
    cloud = NodeQueue("cloud-0", "cloud", cpu_capacity=30.0, simulate_sleep=False)
    try:
        t_local = local.submit(3.0, "t").compute_time_s
        t_edge = edge.submit(3.0, "t").compute_time_s
        t_cloud = cloud.submit(3.0, "t").compute_time_s
        assert t_local > t_edge > t_cloud
        assert t_local == pytest.approx(1.5)
        assert t_edge == pytest.approx(3.0 / 8.0)
        assert t_cloud == pytest.approx(3.0 / 30.0)
    finally:
        local.close()
        edge.close()
        cloud.close()


def test_f_mqtt_pipeline_and_live_loads(tmp_path: Path) -> None:
    env = EdgeCloudEnvironment(num_tasks=10, random_seed=0)
    env.reset(seed=0)
    agent = DQNAgent(env=env, seed=0, learning_starts=10, batch_size=8, buffer_size=100)
    agent.train(timesteps=20)
    model_path = tmp_path / "dqn.zip"
    agent.save_model(model_path)

    svc = DecisionService(model_path=model_path, agent_type="DQN")
    svc.update_node_loads({"load_local": 0.4, "load_edge_1": 0.1, "load_edge_2": 0.2, "load_cloud": 0.05})
    msg = build_task_message(env.current_task, "charge_moyenne", 0, "2026-12-12T10:00:00.000Z")
    dec = svc.decide(msg)
    assert dec["id"] == msg["id"]
    assert dec["cible"] in {"local", "edge", "cloud"}
    assert np.allclose(svc.last_observation[4:], [0.4, 0.1, 0.2, 0.05], atol=1e-6)


def test_g_simulation_cluster_parity() -> None:
    p1_local = LocalNode(node_id=0, cpu_capacity=2.0, load_window=1.0, load_decay_rate=0.5, max_load=0.95)
    nq_local = NodeQueue("local-0", "local", cpu_capacity=2.0, load_window=1.0, load_decay_rate=0.5, max_load=0.95, simulate_sleep=False)
    try:
        for i, (cycles, dt) in enumerate([(1.0, 0.5), (1.5, 1.2), (0.8, 0.3)]):
            task = Task.generate(task_id=i, data_size=2.0, cpu_cycles=cycles, deadline=5.0)
            p1_res = p1_local.execute_task(task)
            nq_res = nq_local.submit(cycles=cycles, task_id=f"t-{i}")
            assert nq_res.compute_time_s == pytest.approx(p1_res.compute_time, rel=1e-5)
            p1_local.advance_time(dt)
            nq_local.advance_time(dt)
            assert nq_local.get_load() == pytest.approx(p1_local.current_load, rel=1e-5)
    finally:
        nq_local.close()
