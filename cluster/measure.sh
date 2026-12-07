#!/usr/bin/env bash
# Mesure sur le cluster le temps d'exécution d'une tâche et le compare à la formule de la simulation.
#
# Usage : bash cluster/measure.sh <taille en Mbit> <calcul en Gcycles> [nombre de mesures]
# Exemples :
#   bash cluster/measure.sh 8 2          # 5 mesures par cible (par défaut)
#   bash cluster/measure.sh 40 2 10      # tâche plus grosse, 10 mesures
#
# Formule de P1 (configs/nodes.yaml) :
#   temps = taille / débit + latence + cycles / capacité
# La mesure retenue est la MÉDIANE des essais (plus stable qu'un essai isolé).
set -euo pipefail

SIZE_MBIT="${1:-8}"
CYCLES="${2:-2}"
RUNS="${3:-5}"
NETWORK="k3d-d6"
DEVICE="d6-device"
BYTES=$(awk -v s="${SIZE_MBIT}" 'BEGIN { printf "%d", s * 125000 }')   # 1 Mbit = 125 000 octets

ip_of() {
  docker inspect -f "{{(index .NetworkSettings.Networks \"${NETWORK}\").IPAddress}}" "$1"
}

# lit des nombres (un par ligne) et affiche : médiane min max
stats() {
  sort -n | awk '{ a[NR] = $1 }
    END { m = (NR % 2) ? a[(NR + 1) / 2] : (a[NR / 2] + a[NR / 2 + 1]) / 2
          print m, a[1], a[NR] }'
}

# nom | conteneur | latence (ms) | débit (Mbit/s) | capacité (Gcycles/s)
CIBLES=(
  "edge-0|k3d-d6-agent-0|5|100|8"
  "edge-1|k3d-d6-agent-1|5|100|8"
  "cloud|k3d-d6-server-0|60|20|30"
)

printf "Tâche : %s Mbit (%s octets), %s Gcycles, %s mesures par cible\n\n" \
  "${SIZE_MBIT}" "${BYTES}" "${CYCLES}" "${RUNS}"
printf "%-8s %13s %17s %14s %9s\n" "cible" "médiane (ms)" "min - max (ms)" "formule (ms)" "écart"

for ligne in "${CIBLES[@]}"; do
  IFS='|' read -r nom conteneur latence debit capacite <<< "${ligne}"
  ip=$(ip_of "${conteneur}")

  # échauffement : une requête sans données, non comptée
  docker exec "${DEVICE}" curl -s -o /dev/null "http://${ip}:8080/" || true

  temps=""
  for _ in $(seq 1 "${RUNS}"); do
    t=$(docker exec "${DEVICE}" sh -c \
      "head -c ${BYTES} /dev/zero | curl -s -o /dev/null -w '%{time_total}' -X POST \
       -H 'Expect:' -H 'Content-Type: application/octet-stream' \
       --data-binary @- 'http://${ip}:8080/task?cycles=${CYCLES}'")
    temps+="${t}"$'\n'
  done

  read -r med mn mx <<< "$(printf '%s' "${temps}" | stats)"
  awk -v n="${nom}" -v med="${med}" -v mn="${mn}" -v mx="${mx}" \
      -v s="${SIZE_MBIT}" -v c="${CYCLES}" -v l="${latence}" -v d="${debit}" -v k="${capacite}" 'BEGIN {
    th = (s / d) * 1000 + l + (c / k) * 1000
    printf "%-8s %13.1f %8.1f - %-6.1f %14.1f %+8.1f%%\n", n, med * 1000, mn * 1000, mx * 1000, th, 100 * (med * 1000 - th) / th
  }'
done
