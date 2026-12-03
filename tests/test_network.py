from pathlib import Path

import pytest

from env.network import NetworkLink
from env.nodes import EdgeServer, build_nodes

CONFIG = Path(__file__).parent.parent / "configs" / "nodes.yaml"


def test_transfer_time_without_loss():
    link = NetworkLink(bandwidth=50.0, latency=0.01)
    assert link.calculate_transfer_time(15.0) == pytest.approx(0.31)


def test_packet_loss_increases_transfer_time():
    link = NetworkLink(bandwidth=50.0, latency=0.01, packet_loss=0.2)
    assert link.calculate_transfer_time(15.0) == pytest.approx(0.385)


def test_get_network_delay_returns_latency():
    assert NetworkLink(bandwidth=50.0, latency=0.08).get_network_delay() == 0.08


def test_zero_size_costs_only_latency():
    link = NetworkLink(bandwidth=50.0, latency=0.01)
    assert link.calculate_transfer_time(0.0) == pytest.approx(0.01)


def test_bigger_data_takes_longer():
    link = NetworkLink(bandwidth=50.0, latency=0.01)
    assert link.calculate_transfer_time(20.0) > link.calculate_transfer_time(5.0)


def test_invalid_bandwidth_raises():
    with pytest.raises(ValueError):
        NetworkLink(bandwidth=0.0, latency=0.01)


def test_invalid_latency_raises():
    with pytest.raises(ValueError):
        NetworkLink(bandwidth=50.0, latency=-0.1)


def test_invalid_packet_loss_raises():
    with pytest.raises(ValueError):
        NetworkLink(bandwidth=50.0, latency=0.01, packet_loss=1.0)
    with pytest.raises(ValueError):
        NetworkLink(bandwidth=50.0, latency=0.01, packet_loss=-0.1)


def test_cloud_link_slower_than_edge_for_big_data():
    nodes = build_nodes(str(CONFIG))
    edge_time = nodes["edge"][0].link.calculate_transfer_time(15.0)
    cloud_time = nodes["cloud"].link.calculate_transfer_time(15.0)
    assert edge_time < cloud_time


def test_edge_server_uses_packet_loss():
    from env.task import Task
    edge = EdgeServer(1, cpu_capacity=4.0, network_latency=0.01,
                      bandwidth=50.0, packet_loss=0.2)
    task = Task.generate(task_id=0, data_size=15.0, cpu_cycles=1.0, deadline=5.0)
    assert edge.transfer_time(task) == pytest.approx(0.385)