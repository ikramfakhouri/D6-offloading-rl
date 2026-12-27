# Rapport — Dashboard Grafana D6-Offloading-RL

## 1. Audit de l'existant
- **Datasource** : `InfluxDB-D6` (`uid: influxdb-d6`, Flux, bucket `d6`), configurée dans `infra/grafana/provisioning/datasources/influxdb.yml`.
- **Provisioning** : `infra/grafana/provisioning/dashboards/dashboards.yml` (`updateIntervalSeconds: 30`).
- **Schéma réel InfluxDB (`bucket: "d6"`, `measurement: "resultats"`)** :
  - **Tags disponibles** : `agent`, `cible`, `scenario`, `seed`.
  - **Absence du tag `source`** : le tag `source` n'existe pas dans InfluxDB ; la distinction simulation (`_sim`) vs cluster (`_cluster`) est portée par le tag `scenario` (ex. `charge_elevee_lien_cluster` vs `charge_elevee_lien_sim`).
  - **Fields disponibles** : `latence` (`ms`), `energie` (`J`), `reward` (`none`), `deadline_respectee` (`boolean`).
  - **Agents présents** : `DQN`, `PPO`, `glouton`, `tout_local`, `tout_cloud`, `aleatoire`.

## 2. Dashboard livré
- **Fichier** : `infra/grafana/provisioning/dashboards/d6-offloading.json` (`uid: d6-offloading`, `version: 2`)
- **Titre** : `D6-Offloading-RL — Performance Analysis`
- **Thème** : sombre (`style: dark`), plage par défaut `now-6h` à `now`, rafraîchissement `10s`.
- **Filtres (variables)** : `agent`, `scenario`, `seed` (tous multi-valeurs avec option `All`).

## 3. Panels et requêtes Flux
1. **Performance Summary** (4 Stat panels) :
   - `Latence moyenne` (`ms`), `Énergie moyenne` (`joule`), `Reward moyen` (`none`), `Deadline Success Rate` (`percent`, conversion booléen `if r._value then 100.0 else 0.0` puis `mean()`).
2. **Latency Comparison** (Time series, `ms`) : `latence` groupée par `agent`, `aggregateWindow(every: v.windowPeriod, fn: mean, createEmpty: false)`.
3. **Energy Consumption** (Time series, `joule`) : `energie` groupée par `agent`.
4. **Average Reward** (Time series, `none`) : `reward` groupée par `agent`.
5. **Deadline Success Rate (%)** (Bar chart horizontal, `percent`) : conversion booléenne `if r._value then 100.0 else 0.0` puis `group(columns: ["agent"]) |> mean()`.
6. **Simulation vs Cluster (par scénario)** (Time series, `ms`) : `latence` groupée par `["agent", "scenario"]` pour comparer `*_sim` et `*_cluster` sans inventer de tag `source`.

## 4. Vérifications effectuées
- `docker compose -f infra/docker-compose.yml ps` : les 4 services (`d6-mosquitto`, `d6-influxdb`, `d6-nodered`, `d6-grafana`) sont `Up` (ports `1883`, `8086`, `1880`, `3000`).
- `schema.tagKeys` et `schema.tagValues` exécutés sur `d6-influxdb` : tags et valeurs confirmés.
- Publication de 3 messages via `viz/publish_replay.py` et requête Flux sur `d6-influxdb` : `3` points ingérés pour `agent=DQN`, `scenario=charge_elevee_lien_cluster`, `seed=100`.
- `curl.exe -s http://localhost:3000/api/health` : Grafana répond sur `http://localhost:3000`.
