#!/usr/bin/env bash
# Crée de zéro le cluster de validation D6 :
#   1 nœud cloud (server-0) + 2 nœuds edge (agent-0, agent-1), l'appareil local d6-device,
#   les limitations réseau de configs/nodes.yaml, et les services de test.
#
# Prérequis : Docker Desktop lancé, k3d et kubectl installés.
# Usage (depuis la racine du dépôt) : bash cluster/create-cluster.sh
# Pour tout supprimer              : bash cluster/create-cluster.sh --delete
set -euo pipefail

CLUSTER="d6"

if [[ "${1:-}" == "--delete" ]]; then
  docker rm -f d6-device >/dev/null 2>&1 || true
  k3d cluster delete "${CLUSTER}" || true
  echo "Cluster et conteneur d6-device supprimés."
  exit 0
fi

if k3d cluster list 2>/dev/null | grep -q "^${CLUSTER} "; then
  echo "Le cluster ${CLUSTER} existe déjà : rien à créer."
else
  k3d cluster create "${CLUSTER}" \
    --servers 1 --agents 2 \
    --k3s-node-label "role=cloud@server:0" \
    --k3s-node-label "role=edge@agent:0" \
    --k3s-node-label "role=edge@agent:1" \
    --k3s-arg "--disable=traefik@server:0"
fi

# Sur certaines machines, "host.docker.internal" ne pointe pas vers l'ordinateur :
# on vise 127.0.0.1 avec le port publié par le load balancer du cluster.
API_PORT=$(docker port "k3d-${CLUSTER}-serverlb" 6443/tcp | head -n 1 | sed 's/.*://')
kubectl config set-cluster "k3d-${CLUSTER}" --server="https://127.0.0.1:${API_PORT}" >/dev/null

echo "Attente des nœuds..."
kubectl wait --for=condition=Ready nodes --all --timeout=180s
kubectl get nodes -L role

# Image des services de test (importée pour éviter un téléchargement depuis les nœuds)
docker pull python:3.12-alpine
k3d image import python:3.12-alpine -c "${CLUSTER}" || echo "Import signalé en erreur : les nœuds téléchargeront l'image eux-mêmes."

kubectl apply -f cluster/worker.yaml
kubectl rollout status daemonset/d6-worker-edge --timeout=180s
kubectl rollout status daemonset/d6-worker-cloud --timeout=180s

bash cluster/network-emulation.sh
echo
echo "Cluster prêt. Mesure : bash cluster/measure.sh 8 2"
