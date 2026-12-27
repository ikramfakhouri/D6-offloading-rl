# Dossier source — D6-Offloading-RL (TDIA2)

Document factuel destiné à la rédaction du rapport final.

## 1. Contexte et sujet
Déchargement de calcul (*task offloading*) dans un système IoT–Edge–Cloud par apprentissage par renforcement (mini-projet TDIA2).

## 2. Architecture globale
- **Simulation** : `env/environment.py` (`EdgeCloudEnvironment`), `contention/env.py` (`ContentionEnv`).
- **Agents RL & heuristiques** : `agents/rl_agents.py` (`DQNAgent`, `PPOAgent`), `agents/heuristics.py` (`AllLocalAgent`, `AllCloudAgent`, `RandomAgent`, `GreedyAgent`).
- **Service de décision** : `service/decision_service.py` (MQTT `d6/tasks/new` → `d6/decisions`, auto-détection 8 vs 11 observations).
- **Pipeline de visualisation** : Mosquitto (1883) → Node-RED (1880, `infra/nodered/flows.json`) → InfluxDB 2 (8086, bucket `d6`, measurement `resultats`) → Grafana (3000, `infra/grafana/provisioning/dashboards/d6-offloading.json`).
- **Cluster k3d** : 1 nœud cloud + 2 nœuds edge + émulation réseau `tc netem` (`cluster/create-cluster.sh`, `cluster/network-emulation.sh`, `cluster/replay.py`).

## 3. Environnement
- **Actions** (`Discrete(3)`) : `0 = local`, `1 = edge` (edge le moins chargé), `2 = cloud` (`agents/heuristics.py`).
- **Observations** : `Box(0, 1, (8,), float32)` dans `EdgeCloudEnvironment` (`data_size`, `cpu_cycles`, `deadline`, `priority`, `load_local`, `load_edge_1`, `load_edge_2`, `load_cloud`) ; `Box(0, 1, (11,), float32)` dans `ContentionEnv` (+ `wait_cloud`, `wait_edge_0`, `wait_edge_1` normalisés par `LINK_WAIT_NORM_S = 5.0`).
- **Récompense (v3)** : `configs/reward.yaml`, `env/reward.py` (`latency_weight: 1.0`, `energy_weight: 1.0`, `deadline_penalty: 2.0`, `priority_scaling: true`, toujours ≤ 0).

## 4. Agents et hyperparamètres
- `DQNAgent` (`configs/dqn.yaml`) et `PPOAgent` (`configs/ppo.yaml`) basés sur Stable-Baselines3 (`MlpPolicy`, `device: cpu`).

## 5. Heuristiques
- `tout_local`, `tout_cloud`, `aleatoire`, `glouton` (`agents/heuristics.py`).

## 6. Protocole expérimental
- **Épisode** : `200` tâches (`configs/tasks.yaml`, `configs/scenarios.yaml`).
- **Graines** (`docs/seeds.md`) : entraînement `1000` (disjoint), évaluation `100–129` (30 graines), tests appariés et IC95 bootstrap (`compare_final.py`).

## 7. Résultats de simulation (30 graines, 100–129)
| Source | Scénario | DQN − glouton | PPO − glouton | Commande de régénération |
|---|---|---:|---:|---|
| `results/final_detail.csv` | `charge_elevee` | `+23,6` | `-4,8` | `.venv\Scripts\python.exe compare_final.py` |
| `results/final_detail.csv` | `charge_tres_elevee` | `+49,9` | `+4,8` | `.venv\Scripts\python.exe compare_final.py` |
| `results/final_detail_lien.csv` | `charge_elevee_lien` | `+178,5` | `+156,6` | `.venv\Scripts\python.exe compare_final.py --env-kind contention` |
| `results/final_detail_lien.csv` | `charge_tres_elevee_lien` | `+63,2` | `+63,4` | `.venv\Scripts\python.exe compare_final.py --env-kind contention` |

## 8. Validation sur le cluster k3d
- **Montage** : `cluster/create-cluster.sh`, `cluster/network-emulation.sh`, rejeu en boucle ouverte (`cluster/replay.py`).
- **Bruit de mesure** : variabilité d'environ `±33` points de reward sur une même graine rejouée deux fois.
- **Énergie** : **NON mesurée** sur le cluster (recopiée depuis la simulation).

## 9. Visualisation Grafana
- Dashboard `D6-Offloading-RL — Performance Analysis` (`infra/grafana/provisioning/dashboards/d6-offloading.json`), alimenté via `viz/publish_replay.py --time-mode deterministic`.

## 10. Reproductibilité
- Dépendances figées dans `requirements-lock.txt` ; tests automatisés dans `tests/` (`221 passed`).

## 11. Limites honnêtes
- Énergie estimée et non mesurée sur cluster ; charge des nœuds estimée par `service/decision_service.py` ; modèle `ContentionEnv` sans files d'attente internes aux nœuds.

## 12. Conformité TDIA2
- Conforme (`reports/AUDIT_CONFORMITE.md`), à l'exception de **Mosquitto TLS et ACL** absents dans `infra/mosquitto/config/mosquitto.conf`.

## 13. Plan du dépôt
- `env/` (simulation), `contention/` (lien partagé), `agents/` (heuristiques + RL), `service/` (service MQTT), `cluster/` (k3d + replay), `infra/` (Docker Compose + Grafana/InfluxDB/Node-RED/Mosquitto), `viz/` (publication Grafana), `configs/`, `tests/`, `reports/`, `docs/`.

## 14. À ne pas affirmer
- Ne **pas** affirmer que DQN bat les heuristiques sur le cluster dans le scénario d'origine (`results/audit/`).
- Ne **pas** affirmer que l'énergie du cluster est mesurée matériellement.
- Ne **pas** affirmer que DQN est meilleur que PPO sur le cluster.
