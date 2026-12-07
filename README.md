# D6-offloading-rl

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