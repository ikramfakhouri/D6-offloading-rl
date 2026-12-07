# Architecture et diagrammes de séquence

Ce document décrit comment les trois parties du projet D6 communiquent. Le format exact des messages est
dans [`interfaces.md`](interfaces.md).

## 1. Vue d'ensemble

```mermaid
flowchart LR
    subgraph P1["Simulation (P1)"]
        ENV["EdgeCloudEnvironment"]
    end
    subgraph P2["Agent RL (P2)"]
        POL["Politique : heuristiques, DQN, PPO"]
    end
    subgraph P3["Infrastructure (P3)"]
        AD["Adaptateur MQTT"]
        MQ["Mosquitto"]
        NR["Node-RED"]
        DB[("InfluxDB")]
        GR["Grafana"]
        CL["Cluster k3d"]
    end

    ENV <--> AD
    POL <--> AD
    AD -->|"d6/tasks/new, d6/decisions, d6/results"| MQ
    MQ -->|"d6/results"| NR
    NR -->|"écriture HTTP"| DB
    DB --> GR
    ENV -. "formule de transfert à valider" .-> CL
```

Pour l'entraînement, l'agent de P2 appelle directement l'environnement de P1 (`env.step`), sans MQTT.
Le circuit MQTT sert à la démonstration, au suivi dans Grafana et à la comparaison entre agents.

## 2. De la simulation au tableau de bord

Cas réel aujourd'hui : l'adaptateur (`scripts/mqtt_adapter.py`) fait tourner l'environnement avec une
politique et publie trois messages par tâche.

```mermaid
sequenceDiagram
    autonumber
    participant AD as Adaptateur MQTT
    participant ENV as Environnement (P1)
    participant POL as Politique (P2)
    participant MQ as Mosquitto
    participant NR as Node-RED
    participant DB as InfluxDB
    participant GR as Grafana

    loop pour chaque tâche
        AD->>ENV: lit la tâche courante
        ENV-->>AD: tâche (taille, cycles, échéance, priorité)
        AD->>MQ: publie d6/tasks/new
        AD->>POL: choisit une destination
        POL-->>AD: local, edge ou cloud
        AD->>MQ: publie d6/decisions
        AD->>ENV: step(action)
        ENV-->>AD: délai, énergie, reward, échéance dépassée
        Note over AD: conversion s en ms, deadline_missed inversé
        AD->>MQ: publie d6/results
        MQ->>NR: d6/results
        NR->>NR: valide champs, types et cible
        alt message valide
            NR->>DB: écriture HTTP (line protocol)
            DB-->>NR: 204
        else message invalide
            NR->>MQ: publie d6/errors
        end
    end

    loop toutes les 10 secondes
        GR->>DB: requêtes Flux
        DB-->>GR: séries temporelles
    end
```

## 3. Validation sur le cluster

`cluster/measure.sh` compare le temps réel d'une tâche sur le cluster k3d avec la formule de P1.

```mermaid
sequenceDiagram
    autonumber
    participant M as measure.sh
    participant D as d6-device
    participant N as Nœud edge ou cloud

    M->>D: docker exec curl (POST des données)
    D->>N: données (latence et débit imposés par tc netem)
    N->>N: pause de cycles divisés par la capacité
    N-->>D: réponse JSON
    D-->>M: temps total mesuré
    M->>M: médiane des essais comparée à la formule de P1
```

## 4. Conversions entre simulation et MQTT

| Grandeur | Simulation (P1) | Message MQTT |
|---|---|---|
| Délai, échéance | secondes | millisecondes |
| Taille des données | Mbit | Mbit |
| Charge de calcul | Gcycles | Gcycles |
| Énergie | joules | joules |
| Échéance dépassée | `deadline_missed` | `deadline_respectee` (inversé) |
