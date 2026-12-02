"""Tâche de calcul à placer sur Local, Edge ou Cloud."""
from dataclasses import dataclass
from enum import Enum


class TaskStatus(Enum):
    PENDING = "pending"            # en attente de décision
    RUNNING = "running"            # en cours d'exécution
    COMPLETED = "completed"        # terminée dans les temps
    DEADLINE_MISSED = "deadline_missed"  # terminée mais en retard


@dataclass
class Task:
    task_id: int
    data_size: float       # Mbit à transférer si offloading
    cpu_cycles: float      # Gcycles de calcul nécessaires
    deadline: float        # durée autorisée (s) après creation_time
    priority: int = 1      # 1 = normale, plus grand = plus urgente
    creation_time: float = 0.0
    status: TaskStatus = TaskStatus.PENDING

    @property
    def absolute_deadline(self) -> float:
        """Instant limite en temps simulé."""
        return self.creation_time + self.deadline

    def remaining_time(self, now: float) -> float:
        """Temps restant avant l'échéance (négatif si dépassée)."""
        return self.absolute_deadline - now

    def check_deadline(self, now: float) -> bool:
        """True si l'échéance est encore respectée à l'instant `now`."""
        return now <= self.absolute_deadline

    def calculate_requirements(self) -> dict:
        """Besoins de la tâche, utiles pour l'observation et le modèle de coût."""
        return {
            "data_size": self.data_size,
            "cpu_cycles": self.cpu_cycles,
            "deadline": self.deadline,
            "priority": self.priority,
        }

    @classmethod
    def generate(cls, task_id: int, data_size: float, cpu_cycles: float,
             deadline: float, priority: int = 1,
             creation_time: float = 0.0) -> "Task":
        return cls(
            task_id=task_id,
            data_size=data_size,
            cpu_cycles=cpu_cycles,
            deadline=deadline,
            priority=priority,
            creation_time=creation_time
        )