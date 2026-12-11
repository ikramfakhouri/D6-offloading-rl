# Historique des versions de la récompense (`RewardCalculator`)

## Version 1 (v1)

À COMPLÉTER par l'équipe.

## Version 2 (v2)

À COMPLÉTER par l'équipe.

## Version 3 (v3 — actuelle)

Définie dans `configs/reward.yaml` et implémentée dans `env/reward.py` (`RewardCalculator`).

### Formule

```text
reward = -( latence_norm + energie_norm + penalite )

latence_norm = latency_weight * min(result.delay / task.deadline, latency_cap)
energie_norm = energy_weight  * (result.energy / energy_ref)
penalite     = deadline_penalty * (task.priority if priority_scaling else 1)   si result.deadline_missed else 0
```

La récompense est toujours `<= 0` : plus elle est proche de `0`, meilleure est la décision.

### Paramètres (`configs/reward.yaml`)

| Paramètre | Valeur | Rôle |
|---|---|---|
| `version` | `v3` | Identifiant de la version |
| `latency_weight` | `1.0` | Poids du terme latence relative |
| `energy_weight` | `1.0` | Poids du terme énergie normalisée |
| `deadline_penalty` | `2.0` | Pénalité de base en cas d'échéance dépassée |
| `latency_cap` | `3.0` | Plafond de `delay / deadline` (évite des valeurs extrêmes) |
| `energy_ref` | `2.0` | Énergie de référence en Joules pour normaliser `result.energy` |
| `priority_scaling` | `true` | Multiplie la pénalité par `task.priority` (1 à 3) |

### Justification

- **Normalisation comparable :** diviser le délai par `task.deadline` (`1.0` = juste à l'échéance) et l'énergie par `energy_ref = 2.0 J` met les deux termes sur le même ordre de grandeur.
- **Plafonnement (`latency_cap = 3.0`) :** stabilise l'apprentissage DQN/PPO lorsque le nœud local sature et produit des délais très élevés.
- **Pénalité pondérée par la priorité :** incite l'agent à protéger en priorité les tâches urgentes (`priority = 3`) contre les dépassements d'échéance.
