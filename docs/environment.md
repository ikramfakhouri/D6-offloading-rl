# Environnement de simulation Edge–Cloud (Personne 1)

Environnement Gymnasium dans lequel un agent décide, pour chaque tâche, où l'exécuter :
**0 = Local, 1 = Edge, 2 = Cloud**.

## 1. Utilisation rapide

```python
from env.experiment_config import ExperimentConfig

cfg = ExperimentConfig.from_yaml("charge_elevee")   # charge_faible | charge_moyenne | charge_elevee
env = cfg.make_env()

obs, info = env.reset(seed=cfg.train_seeds[0])
obs, reward, terminated, truncated, info = env.step(1)
```

Entraînement avec Stable-Baselines3 :

```python
from stable_baselines3 import PPO

model = PPO("MlpPolicy", env, seed=0)
model.learn(total_timesteps=50_000)
```

Règle de reproductibilité : entraîner sur `cfg.train_seeds`, évaluer **uniquement** sur `cfg.eval_seeds`.

## 2. Unités internes

| Grandeur | Unité |
|---|---|
| Taille des données | Mbit |
| Calcul | Gcycles (10⁹ cycles) |
| Capacité des nœuds | Gcycles/s |
| Débit | Mbit/s |
| Temps, latence, échéance | secondes |
| Puissance d'émission | W |
| Énergie | J |

## 3. Observation (8 valeurs, `float32`, normalisées dans [0, 1])

| Indice | Champ | Normalisation |
|---|---|---|
| 0 | `data_size` | divisé par 20 Mbit |
| 1 | `cpu_cycles` | divisé par 4 Gcycles |
| 2 | `deadline` | divisé par 2 s |
| 3 | `priority` | divisé par 3 |
| 4 | `load_local` | charge du nœud local (0 à 1) |
| 5 | `load_edge_1` | charge du nœud edge 1 |
| 6 | `load_edge_2` | charge du nœud edge 2 |
| 7 | `load_cloud` | charge du cloud |

## 4. Actions

| Action | Destination | Remarque |
|---|---|---|
| 0 | Local | calcul sur le dispositif, aucun transfert |
| 1 | Edge | envoyée au nœud edge **le moins chargé** (il y en a 2) |
| 2 | Cloud | calcul très rapide, mais latence et débit moins bons |

## 5. Récompense

```
reward = -( w_lat · min(délai / échéance, 3)
          + w_en  · énergie / 2
          + pénalité · priorité · [échéance dépassée] )
```

Paramètres dans `configs/reward.yaml` (version v3 : `w_lat = 1`, `w_en = 1`, `pénalité = 2`).
La récompense est toujours ≤ 0. Le journal des versions testées est dans `docs/reward_versions.md`.

## 6. Contenu de `info` (retourné par `step`)

| Clé | Type | Unité |
|---|---|---|
| `task_id` | int | |
| `destination` | str | `local`, `edge` ou `cloud` |
| `node_id` | int | nœud qui a exécuté la tâche |
| `delay` | float | s |
| `energy` | float | J |
| `deadline_missed` | bool | |
| `reward` | float | |
| `seed` | int | graine de l'épisode |
| `scenario` | str | nom du scénario |

`reset` retourne `{task_id, seed, scenario}`. Tout `info` est sérialisable en JSON.

### Correspondance avec le contrat MQTT (`docs/interfaces.md`)

| Champ du contrat | Calcul depuis la simulation |
|---|---|
| `id` | `f"t-{task_id:06d}"` |
| `taille` (Mo) | `data_size / 8` |
| `complexite` (Mcycles) | `cpu_cycles × 1000` |
| `echeance` (ms) | `deadline × 1000` |
| `latence` (ms) | `delay × 1000` |
| `energie` (J) | `energy` |
| `deadline_respectee` | `not deadline_missed` |
| `cible` | `destination` |
| `reward`, `seed`, `scenario` | identiques |

## 7. Scénarios (`configs/scenarios.yaml`)

| Scénario | Tâches par seconde | Tâches par épisode |
|---|---|---|
| `charge_faible` | 2 | 200 |
| `charge_moyenne` | 5 | 200 |
| `charge_elevee` | 10 | 200 |
| `charge_tres_elevee` | 15 | 200 |

Graines d'entraînement : 0 à 9. Graines d'évaluation : 100 à 107 (jamais utilisées à l'entraînement).

## 8. Paramètres des nœuds (`configs/nodes.yaml`)

| Nœud | Capacité | Latence | Débit | Énergie |
|---|---|---|---|---|
| Local | 2 Gcycles/s | aucune | aucun | 1 J par Gcycle |
| Edge (×2) | 8 Gcycles/s | 5 ms | 100 Mbit/s | émission 1 W |
| Cloud | 30 Gcycles/s | 60 ms | 20 Mbit/s | émission 2 W |

Équivalent pour `tc netem` sur le cluster k3d : Edge = `delay 5ms rate 100mbit loss 0%`,
Cloud = `delay 60ms rate 20mbit loss 0%`.

### Modèle de charge

- Une tâche de `c` Gcycles ajoute `c / (capacité × load_window)` à la charge du nœud.
- La charge décroît de façon exponentielle avec le temps (`load_decay_rate = 0.5` par seconde).
- Elle est plafonnée à `max_load = 0.95`.
- Temps de calcul = `c / (capacité × (1 − charge))` : un nœud chargé est plus lent.
- Délai total = temps de calcul + temps de transfert (`taille / débit + latence`).

## 9. Calibrage

`python -m scripts.calibrate` compare des politiques simples sur les 3 scénarios. Résultats attendus :

- aucune destination ne gagne partout : à vide, Local est le plus rapide pour environ 5 % des tâches, Edge pour 79 %, Cloud pour 16 % ;
- « glouton » bat « tout local », « tout cloud » et « aléatoire » dans les 3 scénarios ;
- la part du Cloud augmente avec la charge ;
- une politique qui anticipe l'effet de chaque décision sur la charge fait mieux que « glouton » : le RL a de la marge.

Ces politiques servent uniquement à calibrer. Les heuristiques officielles sont celles de Personne 2.

## 10. Organisation du code

| Fichier | Rôle |
|---|---|
| `env/task.py` | `Task`, `TaskStatus` |
| `env/task_generator.py` | `TaskGenerator` (reproductible) |
| `env/common.py` | `NodeType`, `Result` |
| `env/nodes.py` | `ExecutionNode`, `LocalNode`, `EdgeServer`, `CloudServer`, `build_nodes` |
| `env/network.py` | `NetworkLink` |
| `env/reward.py` | `RewardCalculator` |
| `env/environment.py` | `EdgeCloudEnvironment` |
| `env/experiment_config.py` | `ExperimentConfig` |
| `scripts/calibrate.py` | outil de calibration |
| `configs/*.yaml` | tous les paramètres |

## 11. Écarts entre le code et le diagramme de classes

À reporter dans `D6_Class_Diagram.drawio` :

| Classe | Ajouts par rapport au diagramme |
|---|---|
| `Task` | `TaskStatus` (enum), `absolute_deadline`, `remaining_time()` |
| `TaskGenerator` | `from_yaml()`, `params` |
| `ExecutionNode` | `load_window`, `load_decay_rate`, `max_load`, `transfer_time()`, `energy()`, `compute_time()`, `advance_time()` |
| `LocalNode` | `energy_per_gcycle` |
| `EdgeServer`, `CloudServer` | `tx_power`, `link` (un `NetworkLink`) |
| Nouvelles classes | `NodeType` (enum), `Result`, `RewardCalculator`, `ExperimentConfig` |
| `EdgeCloudEnvironment` | `scenario`, `reward_calculator`, `reset(seed)`, `step(action)` |

## 12. Limites connues

- Pas de gigue réseau ni de perte aléatoire : la simulation est déterministe pour une graine donnée.
- Les nœuds n'ont pas de file d'attente explicite : l'attente est représentée par la baisse de capacité due à la charge.
- La validation sur cluster k3d (avec `tc netem`) n'est pas couverte par cet environnement.

## 13. Tests

```
python -m pytest
```