"""Types partagés : NodeType et Result."""
from dataclasses import dataclass
from enum import Enum


class NodeType(Enum):
    LOCAL = 0   # mêmes valeurs que les actions de l'agent : 0=Local, 1=Edge, 2=Cloud
    EDGE = 1
    CLOUD = 2


@dataclass
class Result:
    """Résultat de l'exécution d'une tâche sur un nœud."""
    node_id: int
    node_type: NodeType
    delay: float            # s : calcul + transfert
    compute_time: float     # s
    transfer_time: float    # s (0 en local)
    energy: float           # J
    deadline_missed: bool