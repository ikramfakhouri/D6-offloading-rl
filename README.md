# Cluster de validation (k3d)

Ce dossier reproduit sur un cluster Kubernetes local ce que la simulation de P1 prédit, afin de comparer
les temps d'exécution simulés et mesurés. Il correspond à la partie « validation sur cluster réel » du
sujet D6.

## Architecture

```
d6-device (appareil local, conteneur Docker)
   |   sa sortie réseau est ralentie selon la destination (tc netem)
   |--> k3d-d6-agent-0   (edge,  8 Gcycles/s)    5 ms,  100 Mbit/s
   |--> k3d-d6-agent-1   (edge,  8 Gcycles/s)    5 ms,  100 Mbit/s
   '--> k3d-d6-server-0  (cloud, 30 Gcycles/s)  60 ms,   20 Mbit/s
```

- Les nœuds portent l'étiquette `role=edge` ou `role=cloud`.
- Chaque nœud exécute un petit service HTTP (`worker.yaml`) : il reçoit les données de la tâche, attend
  `cycles / capacité` secondes pour émuler le calcul, puis répond.
- Latences, débits et capacités sont ceux de `configs/nodes.yaml`.
- La latence est appliquée **à l'aller seulement** (sortie de l'appareil), comme dans la simulation :
  `temps = taille / débit + latence + cycles / capacité`.

## Prérequis

Docker Desktop lancé, `k3d` et `kubectl` installés. Prévoir au moins 4 Go de mémoire pour Docker.

## Utilisation

Depuis la racine du dépôt :

| Commande | Effet |
|---|---|
| `bash cluster/create-cluster.sh` | Crée tout : cluster, services de test, émulation réseau |
| `bash cluster/measure.sh 8 2` | Mesure une tâche de 8 Mbit et 2 Gcycles (5 essais, médiane) |
| `bash cluster/measure.sh 40 2 10` | Tâche de 40 Mbit, 10 essais |
| `bash cluster/network-emulation.sh` | Réapplique les limitations réseau |
| `bash cluster/network-emulation.sh --reset` | Retire les limitations |
| `bash cluster/create-cluster.sh --delete` | Supprime le cluster et `d6-device` |

La création dure quelques minutes. Les lignes `ERRO ... content digest ... not found` pendant l'import de
l'image sont sans conséquence : les services démarrent quand même.

## Résultats

Médiane de 5 essais, sur une machine Windows avec Docker Desktop. Les valeurs dépendent de la machine.

| Tâche | Cible | Mesuré (ms) | Formule de P1 (ms) | Écart |
|---|---|---|---|---|
| 0,8 Mbit, 0 Gcycles | edge | 28 | 13 | +15 ms |
| 8 Mbit, 2 Gcycles | edge | 356 | 335 | +6 % |
| 40 Mbit, 2 Gcycles | edge | 694 | 655 | +6 % |
| 0,8 Mbit, 0 Gcycles | cloud | 269 | 100 | +169 ms |
| 8 Mbit, 2 Gcycles | cloud | 766 | 527 | +45 % |
| 40 Mbit, 2 Gcycles | cloud | 2434 | 2127 | +14 % |

### Lecture

- **Edge** : la formule est correcte à environ 6 % près.
- **Cloud** : la formule sous-estime le coût, surtout pour les petites tâches (+169 % à 0,8 Mbit,
  +14 % à 40 Mbit). L'écart relatif diminue quand la tâche grossit.
- Hypothèses compatibles avec les mesures, **non vérifiées directement** :
  - environ 6 % de surcoût proportionnel au transfert, dû aux en-têtes réseau (la formule ne compte que
    les données) ;
  - un surcoût fixe d'environ 3 fois la latence (15 ms sur l'edge, 170 à 215 ms sur le cloud), lié à
    l'ouverture de la connexion TCP.

### Limites

- Une nouvelle connexion TCP est ouverte pour chaque tâche. Avec une connexion persistante, le surcoût fixe
  serait plus faible.
- Le calcul est émulé par une pause, pas exécuté. Seul le réseau est réellement mesuré.
- Un seul client, une tâche à la fois : pas de file d'attente ni de charge sur les nœuds.
- Pas de perte de paquets (`packet_loss: 0` dans `nodes.yaml`).
- Un essai isolé peut s'écarter fortement (par exemple 1335 ms au lieu de 355 ms) : toujours utiliser la
  médiane de plusieurs essais.

## Dépannage

| Problème | Solution |
|---|---|
| `kubectl` ne répond pas (`host.docker.internal`) | `create-cluster.sh` règle l'adresse sur `127.0.0.1` ; à la main : `kubectl config set-cluster k3d-d6 --server=https://127.0.0.1:<port>` (port du conteneur `k3d-d6-serverlb`) |
| `failed to pull image ... no such host` | Problème DNS de Docker : redémarrer Docker Desktop, ou ajouter `"dns": ["8.8.8.8", "1.1.1.1"]` dans *Settings > Docker Engine* |
| `\r: command not found` | Fins de ligne Windows : `sed -i 's/\r$//' cluster/*.sh` |
| Chemin transformé dans Git Bash (`-w /data` par exemple) | Doubler le slash (`//data`) ou préfixer la commande par `MSYS_NO_PATHCONV=1` |
| Mesures instables juste après la création | Attendre une minute que les pods se stabilisent, puis relancer |
