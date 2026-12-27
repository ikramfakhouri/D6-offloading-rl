# Rapport — Dashboard comparatif Grafana (`D6-Offloading-RL`)

## 1. Audit des données InfluxDB (lecture seule)
- **Bucket** : `d6`, **Measurement** : `resultats`.
- **Scénarios présents** :
  - `charge_elevee` (`seed=0`, 6 points parasites issus du générateur de test Node-RED).
  - `charge_elevee_lien_cluster` : `DQN` (seed 100 : 203 points, seeds 101–106 : 200 chacun), `PPO` (seeds 100–106 : 200 chacun), `glouton` (seeds 100–106 : 200 chacun) → **4203 points**.
  - `charge_elevee_lien_sim` : `DQN`, `PPO`, `glouton` (seeds 100–106 : 200 chacun) → **4200 points**.
  - `charge_tres_elevee_lien_cluster` / `charge_tres_elevee_lien_sim` : **NON DISPONIBLE**.
- **Écart 4203 vs 8403** : l'ancien dashboard comptait `4203` sur une source (`_cluster`) et `8403` (`4203 + 4200`) en sommant `_cluster` et `_sim`.
- **Doublons seeds 105 et 106** : aucun doublon conservé (`200` points exacts par `(scenario, agent, seed)`).

## 2. Panneaux du dashboard (`infra/grafana/provisioning/dashboards/d6-offloading.json`)
Variables : `scenario_base`, `source` (`cluster` / `sim`), `agent`, `seed`. Chaque requête filtre explicitement `${scenario_base}_${source}` (ou `_cluster` vs `_sim` côte à côte).
1. `Cohérence — Nombre de tâches par agent`
2. `2a / 2b. Reward moyen par épisode — Cluster vs Simulation`
3. `3a / 3b. Écart par graine (agent - glouton) — Cluster vs Simulation`
4. `4. Échéances respectées (%) par agent`
5. `5. Latence moyenne (ms) par agent et cible`
6. `6. Répartition des cibles par agent (%)`
7. `7. Énergie moyenne estimée (J) par agent`
8. `8. Limites méthodologiques` (panneau texte)
