# Contrat d'interface D6 (version v0.2, proposition)

> **v0.2 : alignée sur le code de P1 (`env/`) et sur le reward v3.** Les valeurs de ce document viennent de `env/task.py`, `env/common.py`, `env/environment.py`, `env/reward.py` et `configs/*.yaml`. Il reste à faire valider les points de la section 7 par P1 et P2.

## 1. Flux général

```
P1 : EdgeCloudEnvironment (simulation)
        |  d6/tasks/new   (nouvelle tâche)
        v
P2 : agent RL / heuristique --> d6/decisions (cible choisie)
        |
        v
exécution simulée (step) ou sur le cluster k3d
        |  d6/results     (résultat mesuré)
        v
Node-RED (validation) --> InfluxDB --> Grafana
```

Les messages MQTT passent par un **adaptateur MQTT** qui convertit les unités de la simulation (secondes, Mbit, Gcycles) vers celles du contrat (voir section 5).

## 2. Topics MQTT

| Topic | Émetteur | Récepteur | Rôle |
|---|---|---|---|
| `d6/tasks/new` | Adaptateur MQTT (à partir de l'environnement de P1) | Agent (P2) | Nouvelle tâche à placer |
| `d6/decisions` | Agent RL (P2) | Node-RED, exécution | Décision de placement |
| `d6/results` | Adaptateur MQTT ou cluster k3d | Node-RED | Résultat après exécution |
| `d6/errors` | Node-RED | (débogage) | Messages rejetés par la validation |

Règles communes : JSON en UTF-8, QoS 1, `timestamp` au format ISO 8601 UTC.

## 3. Formats des messages

### 3.1 Tâche : `d6/tasks/new`

| Champ | Type | Unité / valeurs | Origine dans le code de P1 |
|---|---|---|---|
| `id` | string | `t-000123` | `Task.task_id` (entier), formaté en `t-` + 6 chiffres |
| `timestamp` | string | ISO 8601 UTC | Date d'émission du message |
| `taille` | number | **Mbit** | `Task.data_size` |
| `complexite` | number | **Gcycles** | `Task.cpu_cycles` |
| `echeance` | number | **ms** | `Task.deadline` (en s) multiplié par 1000 |
| `priorite` | integer | 1, 2 ou 3 | `Task.priority` |
| `scenario` | string | `charge_faible`, `charge_moyenne`, `charge_elevee`, `charge_tres_elevee` | `EdgeCloudEnvironment.scenario` |
| `seed` | integer | | `EdgeCloudEnvironment.random_seed` |
| `creation_time` | number (optionnel) | **s** (secondes simulées) | `Task.creation_time` : permet à l'agent de reconstituer le rythme de la simulation |

```json
{
  "id": "t-000123",
  "timestamp": "2026-12-07T10:15:30Z",
  "taille": 8.5,
  "complexite": 1.8,
  "echeance": 900,
  "priorite": 2,
  "scenario": "charge_moyenne",
  "seed": 100,
  "creation_time": 24.691358
}
```

### 3.2 Décision : `d6/decisions`

| Champ | Type | Valeurs | Description |
|---|---|---|---|
| `id` | string | | Identifiant de la tâche |
| `timestamp` | string | ISO 8601 UTC | Date de la décision |
| `cible` | string | `local`, `edge`, `cloud` | Action de l'agent : 0 = local, 1 = edge, 2 = cloud |
| `agent` | string | `DQN`, `PPO`, `tout_local`, `tout_cloud`, `aleatoire`, `glouton` | Politique ayant décidé |

```json
{
  "id": "t-000123",
  "timestamp": "2026-12-07T10:15:30Z",
  "cible": "edge",
  "agent": "PPO"
}
```

### 3.3 Résultat : `d6/results`

| Champ | Type | Unité / valeurs | Origine dans le code de P1 |
|---|---|---|---|
| `id` | string | | `info["task_id"]` formaté |
| `timestamp` | string | ISO 8601 UTC | Date de fin d'exécution |
| `cible` | string | `local`, `edge`, `cloud` | `info["destination"]` |
| `agent` | string | voir 3.2 | Politique ayant décidé |
| `scenario` | string | voir 3.1 | `info["scenario"]` |
| `latence` | number | **ms** | `info["delay"]` (en s) multiplié par 1000 |
| `energie` | number | **J** | `info["energy"]` |
| `deadline_respectee` | boolean | `true` / `false` | **Inverse** de `info["deadline_missed"]` |
| `reward` | number | toujours ≤ 0 | `info["reward"]` |
| `seed` | integer | | `info["seed"]` |

Champs facultatifs (ignorés par Node-RED pour l'instant, utiles pour comparer la simulation et le cluster) :

| Champ | Type | Unité | Origine |
|---|---|---|---|
| `noeud` | integer | 0 = local, 1 et 2 = edge, 3 = cloud | `info["node_id"]` |
| `temps_calcul` | number | ms | `Result.compute_time` multiplié par 1000 |
| `temps_transfert` | number | ms | `Result.transfer_time` multiplié par 1000 |
| `priorite` | integer | 1 à 3 | `Task.priority` |

```json
{
  "id": "t-000123",
  "timestamp": "2026-12-07T10:15:31Z",
  "cible": "edge",
  "agent": "PPO",
  "scenario": "charge_moyenne",
  "latence": 312.4,
  "energie": 0.07,
  "deadline_respectee": true,
  "reward": -0.37,
  "seed": 100,
  "noeud": 1
}
```

## 4. Reward (v3, `configs/reward.yaml`)

```
reward = -( latence_norm + energie_norm + penalite )

latence_norm = min( delai / echeance , 3 )       (1.0 = pile à l'échéance)
energie_norm = energie / 2                        (énergie de référence : 2 J)
penalite     = 2 x priorite   si l'échéance est dépassée, sinon 0
```

Le reward est donc toujours négatif ou nul : plus il est proche de 0, meilleur est le choix. Le dashboard Grafana l'affiche en moyenne par agent.

## 5. Conversion des unités (adaptateur MQTT)

| Grandeur | Simulation (P1) | Contrat MQTT |
|---|---|---|
| Délai | secondes | millisecondes (x 1000) |
| Échéance | secondes | millisecondes (x 1000) |
| Taille des données | Mbit | Mbit (inchangé) |
| Charge de calcul | Gcycles | Gcycles (inchangé) |
| Énergie | joules | joules (inchangé) |
| Échéance dépassée | `deadline_missed` | `deadline_respectee` (inversé) |

Les noms de champs de Node-RED et d'InfluxDB (`latence`, `energie`, `reward`, `deadline_respectee`) restent ceux de la v0.1 : le flow et le dashboard en place continuent de fonctionner sans modification.

## 6. Stockage InfluxDB (côté P3)

- Bucket : `d6`
- Measurement : `resultats`
- Tags : `agent`, `scenario`, `cible`, `seed`
- Champs : `latence` (ms), `energie` (J), `reward`, `deadline_respectee`

## 7. Points à valider avec P1 et P2

- [ ] P1 : confirmer les unités de la section 3 (Mbit, Gcycles, ms) et les noms de scénarios (`charge_faible` 2 tâches/s, `charge_moyenne` 5, `charge_elevee` 10)
- [ ] P1 : qui écrit l'adaptateur MQTT annoncé dans la docstring de `environment.py` ? Proposition : P3, car il fait le lien avec l'infrastructure
- [ ] P2 : liste finale des valeurs du champ `agent`
- [ ] P2 : l'agent reçoit-il les tâches par MQTT ou par appel direct Python (`env.step`) ? Pour l'entraînement, l'appel direct est plus rapide ; MQTT serait réservé à la démonstration et au cluster
- [ ] Tous : champs facultatifs de la section 3.3 : à garder ou à retirer

## 8. Test rapide avec Mosquitto

```bash
docker compose exec mosquitto sh -c 'mosquitto_sub -u "$MQTT_USER" -P "$MQTT_PASSWORD" -t "d6/#" -v'
```

```bash
docker compose exec mosquitto sh -c 'mosquitto_pub -u "$MQTT_USER" -P "$MQTT_PASSWORD" -t "d6/results" -q 1 -m "$0"' '{"id":"t-000001","timestamp":"2026-12-07T10:15:31Z","cible":"edge","agent":"PPO","scenario":"charge_moyenne","latence":312.4,"energie":0.07,"deadline_respectee":true,"reward":-0.37,"seed":100}'
```
