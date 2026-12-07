#!/usr/bin/env bash
# Émulation réseau du cluster D6, avec les valeurs de configs/nodes.yaml (P1).
#
# Principe : un conteneur "d6-device" joue le rôle de l'appareil local. Il est
# branché sur le réseau du cluster k3d, et c'est SA sortie réseau qui est
# ralentie selon la destination. Cela correspond au modèle de la simulation :
#   temps_transfert = taille / débit + latence      (envoi seulement)
#
#   vers edge  (agent-0, agent-1) : 5 ms,  100 Mbit/s
#   vers cloud (server-0)         : 60 ms, 20 Mbit/s
#   autres destinations           : aucune limitation
#
# Usage :
#   bash cluster/network-emulation.sh           applique les limitations
#   bash cluster/network-emulation.sh --reset   les retire
set -euo pipefail

NETWORK="k3d-d6"
DEVICE="d6-device"
IMAGE="nicolaka/netshoot"

EDGE_DELAY="5ms";   EDGE_RATE="100mbit"
CLOUD_DELAY="60ms"; CLOUD_RATE="20mbit"

ip_of() {
  docker inspect -f "{{(index .NetworkSettings.Networks \"${NETWORK}\").IPAddress}}" "$1"
}

tcx() { docker exec "${DEVICE}" tc "$@"; }

ping_avg() {
  # affiche la ligne "rtt min/avg/max" d'un ping de 5 paquets
  docker exec "${DEVICE}" ping -c 5 -q "$1" | grep -E "rtt|round-trip" || echo "ping impossible"
}

# 1. Le conteneur "appareil" (créé une seule fois)
if ! docker ps --format '{{.Names}}' | grep -qx "${DEVICE}"; then
  docker rm -f "${DEVICE}" >/dev/null 2>&1 || true
  docker run -d --name "${DEVICE}" --network "${NETWORK}" \
    --cap-add NET_ADMIN "${IMAGE}" sleep infinity >/dev/null
  echo "Conteneur ${DEVICE} créé."
fi

# 2. Option --reset
if [[ "${1:-}" == "--reset" ]]; then
  tcx qdisc del dev eth0 root 2>/dev/null || true
  echo "Limitations retirées."
  exit 0
fi

EDGE0=$(ip_of k3d-d6-agent-0)
EDGE1=$(ip_of k3d-d6-agent-1)
CLOUD=$(ip_of k3d-d6-server-0)
REF=$(ip_of k3d-d6-serverlb)
echo "edge-0 : ${EDGE0}   edge-1 : ${EDGE1}   cloud : ${CLOUD}   (référence : ${REF})"

# 3. Files d'attente : bandes 1 et 2 = edge, bande 3 = cloud, bande 4 = reste
tcx qdisc del dev eth0 root 2>/dev/null || true
tcx qdisc add dev eth0 root handle 1: prio bands 4 priomap 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3
tcx qdisc add dev eth0 parent 1:1 handle 10: netem delay "${EDGE_DELAY}"  rate "${EDGE_RATE}"
tcx qdisc add dev eth0 parent 1:2 handle 20: netem delay "${EDGE_DELAY}"  rate "${EDGE_RATE}"
tcx qdisc add dev eth0 parent 1:3 handle 30: netem delay "${CLOUD_DELAY}" rate "${CLOUD_RATE}"

# 4. Filtres : chaque destination est envoyée dans sa bande
tcx filter add dev eth0 protocol ip parent 1:0 prio 1 u32 match ip dst "${EDGE0}/32" flowid 1:1
tcx filter add dev eth0 protocol ip parent 1:0 prio 1 u32 match ip dst "${EDGE1}/32" flowid 1:2
tcx filter add dev eth0 protocol ip parent 1:0 prio 1 u32 match ip dst "${CLOUD}/32" flowid 1:3

echo
echo "Configuration appliquée :"
tcx qdisc show dev eth0

echo
echo "Vérification (le ping mesure l'aller-retour ; seul l'aller est ralenti) :"
echo "- edge-0  (attendu : environ 5 ms)"
ping_avg "${EDGE0}"
echo "- cloud   (attendu : environ 60 ms)"
ping_avg "${CLOUD}"
echo "- référence, non limitée (attendu : moins de 1 ms)"
ping_avg "${REF}"
