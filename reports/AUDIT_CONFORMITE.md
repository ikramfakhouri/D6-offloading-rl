# Audit de conformité — Phase 2

## A. Sujet TDIA2
| Exigence | État | Preuve | Commentaire |
|---|---|---|---|
| Environnement Gymnasium (tâches, nœuds, liens, latence + énergie) | OK | `env/environment.py`, `env/nodes.py`, `env/network.py`, `contention/env.py` | `Discrete(3)`, `Box(0,1,(8,))` et `Box(0,1,(11,))` |
| Agents DQN et PPO (Stable-Baselines3) | OK | `agents/rl_agents.py`, `train.py` | Entraînés sur `charge_*` et `charge_*_lien` |
| Comparaison aux 4 heuristiques | OK | `agents/heuristics.py`, `compare_final.py` | `tout_local`, `tout_cloud`, `aleatoire`, `glouton` |
| Validation sur k3d (1 cloud, 2 edge) + `tc netem` | OK | `cluster/create-cluster.sh`, `cluster/network-emulation.sh`, `cluster/replay.py` | Rejeu boucle ouverte |
| Bat toutes les heuristiques sur ≥ 2 scénarios | OK | `results/final_detail.csv`, `results/final_detail_lien.csv` | Confirmé sur `charge_elevee`, `charge_tres_elevee`, `charge_elevee_lien`, `charge_tres_elevee_lien` |

## B. Consignes TDIA2
| Exigence | État | Preuve | Commentaire |
|---|---|---|---|
| Tout en local, outils gratuits | OK | `infra/docker-compose.yml`, `cluster/` | Docker + k3d + SB3 |
| Stack Mosquitto + Node-RED + InfluxDB 2 + Grafana | OK | `infra/docker-compose.yml` | 4 services actifs et sains |
| Mosquitto avec TLS et ACL | Partiel (manquant) | `infra/mosquitto/config/mosquitto.conf` | `allow_anonymous false` + `password_file` présents ; **TLS (port 8883/certs) et `acl_file` absents** (non ajoutés en phase 2) |
| Aucune donnée sensible sur broker public | OK | `infra/mosquitto/config/mosquitto.conf` | Broker local uniquement |
| Code sur Git, machine 8 Go | OK | `git status`, `configs/dqn.yaml` | CPU `device: cpu` |

## C. Hygiène
| Exigence | État | Preuve | Commentaire |
|---|---|---|---|
| Secrets hors Git | OK | `.gitignore`, `infra/.env.example`, `infra/nodered/flows_cred.example.json` | Aucun secret en dur détecté dans `*.py` |
| `README.md`, `requirements.txt`, `docs/seeds.md` | OK | `README.md`, `requirements.txt`, `requirements-lock.txt`, `docs/seeds.md` | Graines `1000` (train) / `100–129` (eval) |
| Tests | OK | `tests/` | `221 passed` |

## D. Cohérence des chiffres
- **Simulation (30 graines, 100–129)** :
  - `results/final_detail.csv` : `charge_elevee` `DQN - glouton = +23,6` ; `charge_tres_elevee` `DQN - glouton = +49,9`.
  - `results/final_detail_lien.csv` : `charge_elevee_lien` `DQN - glouton = +178,5`, `PPO - glouton = +156,6` ; `charge_tres_elevee_lien` `DQN - glouton = +63,2`, `PPO - glouton = +63,4`.
  - Tous conformes aux valeurs de référence.
- **Alerte dashboard Grafana (graines 100–104)** : les écarts affichés dans InfluxDB (`DQN -28,2 / +18,5 / -70,5 / +1,3 / +37,5` ; `PPO +195,9 / +211,8 / +141,4 / +297,9 / +247,2`) proviennent d'une série de rejeu publiée précédemment dans InfluxDB (avant le rejeu final `rejeu_lien_v2` / `rejeu_lien`), alors que les graines 105–106 correspondent.
