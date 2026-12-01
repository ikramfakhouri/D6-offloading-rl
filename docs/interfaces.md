# Contrat d'interface D6 (version de test v0.1)

> **Brouillon de test.** Les champs et les unités sont des propositions, à valider avec P1 (simulation) et P2 (agent RL) avant de passer à la version finale.

## 1. Flux général

```
P1 (simulation) --> d6/tasks/new --> Node-RED --> Agent RL (P2)
                                                      |
Node-RED <------------- d6/decisions <----------------+
   |
   +--> exécution (simulée ou sur k3d) --> d6/results --> Node-RED --> InfluxDB --> Grafana
```

## 2. Topics MQTT

| Topic | Émetteur | Récepteur | Rôle |
|---|---|---|---|
| `d6/tasks/new` | P1 (simulation) | Node-RED / agent | Nouvelle tâche à placer |
| `d6/decisions` | Agent RL (P2) | Node-RED | Décision de placement |
| `d6/results` | Exécution (simulée ou cluster) | Node-RED | Résultat mesuré après exécution |

Règles communes : encodage UTF-8, payload JSON, QoS 1, `timestamp` au format ISO 8601 UTC.

## 3. Formats des messages

### 3.1 Tâche : `d6/tasks/new`

| Champ | Type | Unité / valeurs | Description |
|---|---|---|---|
| `id` | string | ex. `t-000123` | Identifiant unique de la tâche |
| `timestamp` | string | ISO 8601 UTC | Date de création |
| `taille` | number | Mo (à confirmer par P1) | Taille des données de la tâche |
| `complexite` | number | Mcycles (à confirmer par P1) | Charge de calcul |
| `echeance` | number | ms | Délai maximal accepté |
| `scenario` | string | `charge_faible`, `charge_elevee` (à confirmer) | Scénario de charge en cours |
| `seed` | integer | | Graine aléatoire (reproductibilité) |

```json
{
  "id": "t-000123",
  "timestamp": "2026-12-01T10:15:30Z",
  "taille": 2.5,
  "complexite": 800,
  "echeance": 500,
  "scenario": "charge_elevee",
  "seed": 42
}
```

### 3.2 Décision : `d6/decisions`

| Champ | Type | Valeurs | Description |
|---|---|---|---|
| `id` | string | | Identifiant de la tâche concernée |
| `timestamp` | string | ISO 8601 UTC | Date de la décision |
| `cible` | string | `local`, `edge`, `cloud` | Lieu d'exécution choisi |
| `agent` | string | `DQN`, `PPO`, `tout_local`, `tout_cloud`, `aleatoire`, `glouton` | Politique ayant décidé |

```json
{
  "id": "t-000123",
  "timestamp": "2026-12-01T10:15:30Z",
  "cible": "edge",
  "agent": "PPO"
}
```

### 3.3 Résultat : `d6/results`

| Champ | Type | Unité / valeurs | Description |
|---|---|---|---|
| `id` | string | | Identifiant de la tâche |
| `timestamp` | string | ISO 8601 UTC | Date de fin d'exécution |
| `cible` | string | `local`, `edge`, `cloud` | Lieu d'exécution réel |
| `agent` | string | voir 3.2 | Politique ayant décidé |
| `scenario` | string | voir 3.1 | Scénario de charge |
| `latence` | number | ms | Latence totale mesurée |
| `energie` | number | J (à confirmer par P1) | Énergie consommée |
| `deadline_respectee` | boolean | `true` / `false` | Échéance tenue |
| `reward` | number | | Récompense reçue par l'agent |
| `seed` | integer | | Graine aléatoire |

```json
{
  "id": "t-000123",
  "timestamp": "2026-12-01T10:15:31Z",
  "cible": "edge",
  "agent": "PPO",
  "scenario": "charge_elevee",
  "latence": 180.4,
  "energie": 0.35,
  "deadline_respectee": true,
  "reward": -0.42,
  "seed": 42
}
```

## 4. Stockage InfluxDB (côté P3)

- Bucket : `d6`
- Measurement : `resultats`
- Tags : `agent`, `scenario`, `cible`, `seed`
- Champs : `latence`, `energie`, `reward`, `deadline_respectee`

## 5. Test rapide avec Mosquitto

Abonnement dans un terminal :

```bash
mosquitto_sub -h localhost -t "d6/#" -v
```

Publication d'un résultat de test dans un autre terminal :

```bash
mosquitto_pub -h localhost -t "d6/results" -q 1 -m '{"id":"t-000001","timestamp":"2026-12-01T10:15:31Z","cible":"edge","agent":"PPO","scenario":"charge_elevee","latence":180.4,"energie":0.35,"deadline_respectee":true,"reward":-0.42,"seed":42}'
```

## 6. Points à valider avec P1 et P2

- [ ] P1 : unités de `taille`, `complexite`, `energie` et noms exacts des scénarios
- [ ] P2 : liste finale des noms d'agents et définition du `reward`
- [ ] Tous : ajouter d'autres champs si nécessaire (ex. charge des nœuds, débit du lien)
