from pathlib import Path

import pytest

from env.common import NodeType
from env.nodes import ExecutionNode, build_nodes
from env.task import Task

# Valeurs FIGÉES : ces tests vérifient les formules, pas la calibration.
CONFIG = Path(__file__).parent / "fixtures" / "nodes_test.yaml"


def make_task(data_size=1.0, cpu_cycles=1.0, deadline=5.0):
    return Task.generate(task_id=0, data_size=data_size,
                         cpu_cycles=cpu_cycles, deadline=deadline)


def make_nodes():
    nodes = build_nodes(str(CONFIG))
    return nodes["local"], nodes["edge"][0], nodes["cloud"]


def delays(task):
    local, edge, cloud = make_nodes()
    return (local.estimate_execution_time(task),
            edge.estimate_execution_time(task),
            cloud.estimate_execution_time(task))


def test_execution_node_is_abstract():
    with pytest.raises(TypeError):
        ExecutionNode(0, NodeType.LOCAL, 1.0)


def test_node_types_and_action_values():
    local, edge, cloud = make_nodes()
    assert (local.node_type, edge.node_type, cloud.node_type) == (
        NodeType.LOCAL, NodeType.EDGE, NodeType.CLOUD)
    assert [t.value for t in NodeType] == [0, 1, 2]


def test_compute_time_when_idle():
    local, _, _ = make_nodes()
    assert local.compute_time(make_task(cpu_cycles=2.0)) == pytest.approx(2.0)


def test_local_has_no_transfer():
    local, _, _ = make_nodes()
    assert local.transfer_time(make_task(data_size=15.0)) == 0.0


def test_edge_transfer_time():
    _, edge, _ = make_nodes()
    assert edge.transfer_time(make_task(data_size=15.0)) == pytest.approx(0.31)


def test_cloud_transfer_time():
    _, _, cloud = make_nodes()
    assert cloud.transfer_time(make_task(data_size=15.0)) == pytest.approx(0.83)


def test_local_is_best_for_light_data_heavy_task():
    d_local, d_edge, d_cloud = delays(make_task(data_size=15.0, cpu_cycles=0.1))
    assert d_local < d_edge and d_local < d_cloud


def test_edge_is_best_for_medium_task():
    d_local, d_edge, d_cloud = delays(make_task(data_size=15.0, cpu_cycles=2.0))
    assert d_edge < d_local and d_edge < d_cloud


def test_cloud_is_best_for_compute_heavy_task():
    d_local, d_edge, d_cloud = delays(make_task(data_size=0.5, cpu_cycles=10.0))
    assert d_cloud < d_local and d_cloud < d_edge


def test_execute_matches_estimate():
    _, edge, _ = make_nodes()
    task = make_task(data_size=5.0, cpu_cycles=2.0)
    estimate = edge.estimate_execution_time(task)
    assert edge.execute_task(task).delay == pytest.approx(estimate)


def test_execute_increases_load():
    local, _, _ = make_nodes()
    assert local.current_load == 0.0
    local.execute_task(make_task(cpu_cycles=1.0))
    assert local.current_load == pytest.approx(0.2)


def test_load_slows_node_down():
    local, _, _ = make_nodes()
    task = make_task(cpu_cycles=1.0)
    idle = local.estimate_execution_time(task)
    local.current_load = 0.5
    assert local.estimate_execution_time(task) == pytest.approx(2 * idle)


def test_load_is_clamped():
    local, _, _ = make_nodes()
    local.update_load(5.0)
    assert local.current_load == local.max_load
    local.update_load(-5.0)
    assert local.current_load == 0.0


def test_advance_time_reduces_load():
    local, _, _ = make_nodes()
    local.current_load = 0.5
    local.advance_time(1.0)
    assert local.current_load == pytest.approx(0.5 * 0.6065306, rel=1e-4)


def test_local_energy():
    local, _, _ = make_nodes()
    assert local.execute_task(make_task(cpu_cycles=3.0)).energy == pytest.approx(6.0)


def test_edge_energy_is_transmission_energy():
    _, edge, _ = make_nodes()
    result = edge.execute_task(make_task(data_size=15.0, cpu_cycles=1.0))
    assert result.energy == pytest.approx(0.5 * 0.31)


def test_deadline_missed_flag():
    local, edge, _ = make_nodes()
    assert local.execute_task(make_task(cpu_cycles=10.0, deadline=5.0)).deadline_missed is True
    assert edge.execute_task(make_task(data_size=1.0, cpu_cycles=1.0, deadline=5.0)).deadline_missed is False


def test_build_nodes_from_yaml():
    nodes = build_nodes(str(CONFIG))
    assert len(nodes["edge"]) == 2
    ids = [nodes["local"].node_id, *[e.node_id for e in nodes["edge"]], nodes["cloud"].node_id]
    assert len(set(ids)) == 4


def test_diagram_method_names():
    local, edge, cloud = make_nodes()
    task = make_task()
    assert local.execute_locally(task).node_type == NodeType.LOCAL
    assert edge.execute_at_edge(task).node_type == NodeType.EDGE
    assert cloud.execute_in_cloud(task).node_type == NodeType.CLOUD