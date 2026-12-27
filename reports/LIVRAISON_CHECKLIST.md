# Checklist de livraison — D6-Offloading-RL (`chore/livraison`)

## Vérifications automatisées
- [x] Branche dédiée `chore/livraison` créée sans `push` ni réécriture d'historique.
- [x] Phase 1 : AST sans docstrings identique (`oui`) sur les 28 fichiers `.py` vérifiés (`reports/NETTOYAGE_COMMENTAIRES.md`).
- [x] Phase 2 : Audit de conformité TDIA2 et cohérence des CSV (`reports/AUDIT_CONFORMITE.md`).
- [x] Phase 3 : Dashboard Grafana `d6-offloading.json` validé (`json.load`), plage fixe `2026-12-13T11:55:00Z` → `12:10:00Z`, actualisation désactivée.
- [x] Phase 4 : Dossier source factuel rédigé (`reports/RAPPORT_SOURCE.md`).
- [x] Aucun secret en dur détecté dans le code Python.

## Actions manuelles restantes (à faire par l'équipe)
- [ ] Changer le mot de passe MQTT dans `infra/.env` (et dans Node-RED si nécessaire).
- [ ] Prendre les captures d'écran finales dans Grafana (`http://localhost:3000/d/d6-offloading`).
- [ ] Libérer le cluster k3d après les captures : `bash cluster/create-cluster.sh --delete`.
- [ ] Effectuer les commits et ouvrir la Pull Request depuis `chore/livraison`.

## Non vérifié dans cette session
- Rendu visuel final des 4 panneaux corrigés dans le navigateur après désactivation de l'actualisation.
- Activation de Mosquitto TLS (8883) et ACL (`acl_file`).
