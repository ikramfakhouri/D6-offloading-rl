# D6-offloading-rl

Déchargement de calcul edge-cloud par apprentissage par renforcement : chaque tâche s'exécute en local,
sur un serveur edge ou dans le cloud.

## Environnement de simulation (Personne 1)

Environnement Gymnasium d'offloading Local / Edge / Cloud pour l'agent RL.

### Installation

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Commandes utiles

```powershell
python -m pytest
python -m scripts.calibrate
```

Documentation complète : [docs/environment.md](docs/environment.md)

Elle présente l'observation, les actions, la récompense, les scénarios et la correspondance avec le contrat MQTT.

## Infrastructure et monitoring (Personne 3)

Chaîne : adaptateur MQTT → Mosquitto → Node-RED → InfluxDB → Grafana.

### Prérequis

- Docker Desktop
- 8 Go de RAM (16 Go conseillés pour Kubernetes)
- `k3d` et `kubectl` pour le cluster de validation

### Lancer les services

```powershell
cd infra
cp .env.example .env    # première fois seulement
# modifier les mots de passe et le token dans .env avant de continuer
docker compose up -d
docker compose ps
```

### Charger les flows Node-RED

À faire après la première installation. Cette commande remplace les flows présents dans le conteneur.

```powershell
cp nodered/flows_cred.example.json nodered/flows_cred.json
# modifier le mot de passe MQTT dans nodered/flows_cred.json pour qu'il corresponde à infra/.env
docker compose cp nodered/flows.json nodered:/data/flows.json
docker compose cp nodered/flows_cred.json nodered:/data/flows_cred.json
docker compose restart nodered
cd ..
```

### Interfaces

| Service | Adresse |
|---|---|
| Node-RED | http://localhost:1880 |
| Grafana (dossier D6) | http://localhost:3000 |
| InfluxDB | http://localhost:8086 |
| Mosquitto (MQTT) | localhost:1883 |

### Envoyer des résultats de simulation

Depuis la racine du dépôt, avec l'environnement Python activé :

```powershell
python -m scripts.mqtt_adapter --dry-run --tasks 3
python -m scripts.mqtt_adapter --policy glouton --scenario charge_moyenne --tasks 200
```

Politiques disponibles : `tout_local`, `tout_cloud`, `aleatoire`, `glouton`.
Les agents DQN et PPO ne sont pas encore branchés sur l'adaptateur.

Les boutons de test de Node-RED génèrent des valeurs fictives (`seed=0`), à ne pas présenter comme des résultats.

### Cluster de validation (k3d)

Voir [cluster/README.md](cluster/README.md).

### Limites actuelles

- Mosquitto exige un identifiant (`MQTT_USER` / `MQTT_PASSWORD` dans `.env`), mais sans TLS ni ACL.

## Documentation

- [Architecture et diagrammes de séquence](docs/architecture.md)
- [Contrat d'interface MQTT](docs/interfaces.md)
- [Environnement de simulation](docs/environment.md)

## Visualisation Grafana des résultats finaux

1. Copier `infra/.env.example` vers `infra/.env` et renseigner les identifiants locaux.
2. Démarrer la pile Docker (`Mosquitto`, `Node-RED`, `InfluxDB`, `Grafana`) :

```powershell
docker compose -f infra/docker-compose.yml up -d
```

3. Publier les 21 CSV finaux de `results/rejeu_lien/` (mode `deterministic`, base fixe `2026-12-13T12:00:00Z`) :

```powershell
.venv\Scripts\python.exe viz\publish_replay.py (Get-ChildItem results\rejeu_lien\replay_*.csv) --source real --time-mode deterministic
.venv\Scripts\python.exe viz\publish_replay.py (Get-ChildItem results\rejeu_lien\replay_*.csv) --source sim --time-mode deterministic
```

4. Ouvrir `http://localhost:3000/d/d6-offloading` (plage par défaut `2026-12-13 11:55:00` → `12:10:00` UTC).
