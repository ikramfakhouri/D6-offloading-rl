"""Calcul de la récompense (package Simulation Environment)."""
import yaml


class RewardCalculator:
    """reward = -(latence normalisée + énergie normalisée + pénalité d'échéance)."""

    def __init__(self, latency_weight=1.0, energy_weight=1.0, deadline_penalty=2.0,
                 latency_cap=3.0, energy_ref=2.0, priority_scaling=True, version="v3"):
        self.latency_weight = latency_weight
        self.energy_weight = energy_weight
        self.deadline_penalty = deadline_penalty
        self.latency_cap = latency_cap
        self.energy_ref = energy_ref
        self.priority_scaling = priority_scaling
        self.version = version

    @classmethod
    def from_yaml(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(**yaml.safe_load(f))

    def terms(self, result, task):
        """Les trois termes du coût, tous positifs."""
        # délai relatif à l'échéance : 1.0 = pile à l'échéance, plafonné
        latency = min(result.delay / task.deadline, self.latency_cap)
        energy = result.energy / self.energy_ref
        penalty = 0.0
        if result.deadline_missed:
            penalty = self.deadline_penalty * (task.priority if self.priority_scaling else 1)
        return {"latency": self.latency_weight * latency,
                "energy": self.energy_weight * energy,
                "penalty": penalty}

    def cost(self, result, task):
        """Coût sans la pénalité (latence + énergie)."""
        t = self.terms(result, task)
        return t["latency"] + t["energy"]

    def reward(self, result, task):
        """Récompense donnée à l'agent (toujours <= 0)."""
        t = self.terms(result, task)
        return -(t["latency"] + t["energy"] + t["penalty"])