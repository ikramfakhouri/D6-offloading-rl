"""Nœuds d'exécution Local / Edge / Cloud (package Edge–Cloud Infrastructure)."""
from env.network import NetworkLink
import math
from abc import ABC, abstractmethod

import yaml

from env.common import NodeType, Result
from env.task import Task


class ExecutionNode(ABC):
    def __init__(self, node_id: int, node_type: NodeType, cpu_capacity: float,
                 current_load: float = 0.0, load_window: float = 5.0,
                 load_decay_rate: float = 0.5, max_load: float = 0.95):
        self.node_id = node_id
        self.node_type = node_type
        self.cpu_capacity = cpu_capacity          # Gcycles/s
        self.current_load = current_load          # entre 0 et max_load
        self.load_window = load_window
        self.load_decay_rate = load_decay_rate
        self.max_load = max_load

    @property
    def available_resources(self) -> float:
        """Puissance de calcul encore disponible (Gcycles/s)."""
        return self.cpu_capacity * (1.0 - self.current_load)

    # --- à définir dans chaque sous-classe ---
    @abstractmethod
    def transfer_time(self, task: Task) -> float:
        """Temps de transfert des données vers le nœud (s)."""

    @abstractmethod
    def energy(self, task: Task) -> float:
        """Énergie dépensée par le dispositif pour cette tâche (J)."""

    # --- logique commune ---
    def compute_time(self, task: Task) -> float:
        return task.cpu_cycles / self.available_resources

    def estimate_execution_time(self, task: Task) -> float:
        """Délai estimé, sans modifier l'état du nœud."""
        return self.compute_time(task) + self.transfer_time(task)

    def execute_task(self, task: Task) -> Result:
        compute = self.compute_time(task)
        transfer = self.transfer_time(task)
        delay = compute + transfer
        result = Result(
            node_id=self.node_id,
            node_type=self.node_type,
            delay=delay,
            compute_time=compute,
            transfer_time=transfer,
            energy=self.energy(task),
            deadline_missed=delay > task.deadline,
        )
        # la tâche occupe le nœud : sa charge augmente
        self.update_load(task.cpu_cycles / (self.cpu_capacity * self.load_window))
        return result

    def update_load(self, delta: float) -> None:
        self.current_load = min(self.max_load, max(0.0, self.current_load + delta))

    def advance_time(self, dt: float) -> None:
        """Fait passer le temps : la charge redescend (décroissance exponentielle)."""
        self.current_load *= math.exp(-self.load_decay_rate * dt)


class LocalNode(ExecutionNode):
    def __init__(self, node_id: int, cpu_capacity: float,
                 energy_per_gcycle: float = 2.0, **kwargs):
        super().__init__(node_id, NodeType.LOCAL, cpu_capacity, **kwargs)
        self.energy_per_gcycle = energy_per_gcycle

    def transfer_time(self, task: Task) -> float:
        return 0.0                                  # rien à transférer

    def energy(self, task: Task) -> float:
        return self.energy_per_gcycle * task.cpu_cycles

    def execute_locally(self, task: Task) -> Result:
        return self.execute_task(task)


class EdgeServer(ExecutionNode):
    def __init__(self, node_id: int, cpu_capacity: float, network_latency: float,
                 bandwidth: float, tx_power: float = 0.5,
                 packet_loss: float = 0.0, **kwargs):
        super().__init__(node_id, NodeType.EDGE, cpu_capacity, **kwargs)
        self.network_latency = network_latency      # s
        self.bandwidth = bandwidth                  # Mbit/s
        self.tx_power = tx_power                    # W
        self.link = NetworkLink(bandwidth=bandwidth, latency=network_latency,
                                packet_loss=packet_loss)

    def transfer_time(self, task: Task) -> float:
        return self.link.calculate_transfer_time(task.data_size)

    def energy(self, task: Task) -> float:
        return self.tx_power * self.transfer_time(task)

    def execute_at_edge(self, task: Task) -> Result:
        return self.execute_task(task)
    
class CloudServer(ExecutionNode):
    def __init__(self, node_id: int, cpu_capacity: float, network_latency: float,
                 bandwidth: float, tx_power: float = 0.5,
                 packet_loss: float = 0.0, **kwargs):
        super().__init__(node_id, NodeType.CLOUD, cpu_capacity, **kwargs)
        self.network_latency = network_latency
        self.bandwidth = bandwidth
        self.tx_power = tx_power
        self.link = NetworkLink(bandwidth=bandwidth, latency=network_latency,
                                packet_loss=packet_loss)

    def transfer_time(self, task: Task) -> float:
        return self.link.calculate_transfer_time(task.data_size)

    def energy(self, task: Task) -> float:
        return self.tx_power * self.transfer_time(task)

    def execute_in_cloud(self, task: Task) -> Result:
        return self.execute_task(task)



def build_nodes(path: str) -> dict:
    """Construit 1 Local + 2 Edge + 1 Cloud à partir de configs/nodes.yaml."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    shared = {k: cfg[k] for k in ("load_window", "load_decay_rate", "max_load") if k in cfg}
    return {
        "local": LocalNode(**cfg["local"], **shared),
        "edge": [EdgeServer(**e, **shared) for e in cfg["edge"]],
        "cloud": CloudServer(**cfg["cloud"], **shared),
    }