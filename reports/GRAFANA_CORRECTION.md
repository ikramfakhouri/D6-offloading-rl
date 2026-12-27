# Rapport — Correction du dashboard Grafana (`d6-offloading`)

## 1. Fichiers modifiés
- `infra/grafana/provisioning/dashboards/d6-offloading.json` (`version: 4`, plage par défaut `2026-12-13T11:55:00Z` → `2026-12-13T12:10:00Z`)
- `viz/publish_replay.py` (`--time-mode deterministic` par défaut, base fixe `2026-12-13T12:00:00.000Z` + `creation_time`, déduplication +1 ms par jeu d'étiquettes `(agent, scenario, cible, seed)`)
- `tests/test_publish_replay.py` (4 tests passés)

## 2. Causes corrigées
1. **2803 / 2800 / 2800 dans le panneau 1** : provenait de l'agrégation sur `_cluster` + `_sim` sans filtre explicite sur `${scenario_base}_${source}`.
2. **Étiquettes brutes (`_value {_start=..., agent="DQN"}`)** : corrigé via `"displayName": "${__field.labels.agent}"` sur le panneau Stat 1.
3. **Erreur `Bar charts requires a string or time field`** : `group(columns: ["agent"])` produisait une table séparée par agent. L'ajout de `|> keep(columns: ["agent", "_value"]) |> group()` (ou `pivot` + `|> group()`) fusionne le résultat en **une seule table** avec la colonne texte `agent`.
