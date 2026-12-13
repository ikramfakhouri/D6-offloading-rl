# Service de décision RL (Tâche 9)

Service Python qui reçoit les tâches sur MQTT (`d6/tasks/new`), estime l'état des nœuds à partir de `env/nodes.py`, interroge un modèle entraîné (`DQN` ou `PPO`) et publie la décision sur `d6/decisions`.

## Variables d'environnement

| Variable | Défaut | Description |
|---|---|---|
| `MQTT_HOST` | `localhost` | Hôte du broker Mosquitto |
| `MQTT_PORT` | `1883` | Port MQTT |
| `MQTT_USER` | *(vide)* | Identifiant MQTT (obligatoire avec la config de P3 dans `infra/.env`) |
| `MQTT_PASSWORD` | *(vide)* | Mot de passe MQTT |
| `MODEL_PATH` | `models/dqn_charge_moyenne.zip` | Chemin vers le modèle SB3 `.zip` |
| `AGENT` | `DQN` | Type d'agent (`DQN` ou `PPO`) |

## Format des messages

Entrée (`d6/tasks/new`) :
```json
{
  "id": "t-000001",
  "timestamp": "2026-12-08T10:15:30.000Z",
  "taille": 8.5,
  "complexite": 1.8,
  "echeance": 900.0,
  "priorite": 2,
  "scenario": "charge_moyenne",
  "seed": 100,
  "creation_time": 0.214512
}
```

Sortie (`d6/decisions`) :
```json
{
  "id": "t-000001",
  "timestamp": "2026-12-08T10:15:30.005Z",
  "cible": "edge",
  "agent": "DQN"
}
```

## Lancement local

Test hors-ligne (`--dry-run`, sans broker) :
```powershell
.venv\Scripts\python.exe -m service.decision_service --dry-run --input service/sample_tasks.json --model-path models/dqn_charge_elevee.zip --agent DQN
```

Mode MQTT (avec Mosquitto lancé et `MQTT_USER`/`MQTT_PASSWORD` définis) :
```powershell
.venv\Scripts\python.exe -m service.decision_service --host localhost --port 1883 --model-path models/dqn_charge_moyenne.zip --agent DQN
```

## Docker

Note : l'image installe `torch` (CPU), qui reste volumineux (~500–800 Mo dans l'image finale).

Construction et lancement depuis la racine du dépôt :
```bash
docker build -f service/Dockerfile -t d6-decision-service .
docker run --rm --network d6_d6net --env-file infra/.env -e MQTT_HOST=mosquitto -v "$(pwd)/models:/app/models:ro" d6-decision-service
```

Exemple de bloc à ajouter dans `infra/docker-compose.yml` (côté P3) :
```yaml
  decision-service:
    build:
      context: ..
      dockerfile: service/Dockerfile
    container_name: d6-decision-service
    restart: unless-stopped
    environment:
      MQTT_HOST: mosquitto
      MQTT_PORT: 1883
      MQTT_USER: ${MQTT_USER}
      MQTT_PASSWORD: ${MQTT_PASSWORD}
      MODEL_PATH: /app/models/dqn_charge_moyenne.zip
      AGENT: DQN
    volumes:
      - ../models:/app/models:ro
    depends_on:
      mosquitto:
        condition: service_healthy
    networks:
      - d6net
```

## Limites connues

- **Charge estimée, non mesurée :** les messages `d6/tasks/new` ne contiennent pas les charges réelles des nœuds. Le service les estime en mémoire via le modèle mathématique de `env/nodes.py` (hausse après décision, décroissance exponentielle entre tâches).
- **Détection automatique 8 / 11 valeurs :** si le modèle chargé attend 11 valeurs (`ContentionEnv`, scénarios `_lien`), le service ajoute automatiquement les 3 attentes de lien normalisées (`[cloud, edge-0, edge-1]`). Sinon (8 valeurs), le comportement reste inchangé.
- **Temps simulé vs horloge réelle :** si le champ optionnel `creation_time` (secondes simulées) est présent, la décroissance utilise `creation_time` (indépendamment de l'horloge réelle `timestamp`). Si `creation_time` recule par rapport au message précédent (nouvel épisode ou désordre), le service réinitialise les charges (`reset_state()`). Si `creation_time` est absent, la décroissance se base sur l'écart entre `timestamp` ISO.
