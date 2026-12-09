# Convention des graines aléatoires (reproductibilité)

Pour éviter toute fuite entre entraînement et évaluation, les jeux de graines sont **strictement disjoints** :

| Usage | Graines | Fichier(s) |
|---|---|---|
| Entraînement RL (DQN, PPO) | `1000` (défaut), `2001..2005` (multi-seed) | `configs/dqn.yaml`, `configs/ppo.yaml`, `train_multiseed.py` |
| Entraînement P1 (`ExperimentConfig`) | `0..9` | `configs/scenarios.yaml` |
| Évaluation rapide (`train.py`) | `100..104` | `configs/dqn.yaml`, `configs/ppo.yaml` |
| Évaluation finale (`compare_final.py`) | `100..129` (30 graines) | `compare_final.py` |
| Calibration / adaptateur MQTT | `100..107` / `100` | `scripts/calibrate.py`, `scripts/mqtt_adapter.py` |

Règle générale : une graine utilisée à l'entraînement ne doit **jamais** apparaître dans `eval_seeds`.
