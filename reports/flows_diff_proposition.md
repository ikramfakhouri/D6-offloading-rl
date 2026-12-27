# Proposition de diff minimal — `infra/nodered/flows.json` (P3)

Ce changement est **additif** et ne casse pas les messages existants.
> **Note** : `infra/nodered/flows.json` appartient à P3 et vit dans le volume Docker (`nodered_data:/data`) : après modification, il faut le réimporter dans Node-RED.

## 1. Diff minimal sur `infra/nodered/flows.json` (nœud « Valider + line protocol »)

```diff
 const line = 'resultats' +
     ',agent=' + esc(d.agent) +
     ',scenario=' + esc(d.scenario) +
     ',cible=' + esc(d.cible) +
     ',seed=' + esc(seed) +
     ' latence=' + d.latence +
     ',energie=' + d.energie +
     ',reward=' + d.reward +
-    ',deadline_respectee=' + d.deadline_respectee +
+    ',deadline_respectee=' + d.deadline_respectee +
+    (typeof d.temps_attente === 'number' && isFinite(d.temps_attente) ? ',temps_attente=' + d.temps_attente : '') +
+    (typeof d.temps_calcul === 'number' && isFinite(d.temps_calcul) ? ',temps_calcul=' + d.temps_calcul : '') +
+    (typeof d.temps_transfert === 'number' && isFinite(d.temps_transfert) ? ',temps_transfert=' + d.temps_transfert : '') +
     ' ' + ts;
```

## 2. Modification correspondante de `viz/publish_replay.py`

Dans `row_to_result_message`, ajouter `temps_attente` (ms) à côté de `temps_calcul` et `temps_transfert` (déjà publiés quand finis et non NaN) :

```python
wait_s = _optional_float(row.get("wait_time_s"))
if wait_s is not None:
    msg["temps_attente"] = round(wait_s * 1000.0, 3)
```
