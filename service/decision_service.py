"""Service de décision RL (sans dépendance réseau dans DecisionService + client MQTT)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from agents.rl_agents import DQNAgent, PPOAgent
from contention.env import LINK_WAIT_NORM_S
from env.environment import ACTIONS
from env.nodes import build_nodes

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_NODES_PATH = ROOT_DIR / "configs" / "nodes.yaml"
DEFAULT_TASKS_PATH = ROOT_DIR / "configs" / "tasks.yaml"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "dqn_charge_moyenne.zip"

TOPIC_TASKS = "d6/tasks/new"
TOPIC_DECISIONS = "d6/decisions"
TOPIC_NODE_LOADS = "d6/nodes/load"
MQTT_QOS = 1

DEFAULT_MQTT_HOST = "localhost"
DEFAULT_MQTT_PORT = 1883
DEFAULT_AGENT_TYPE = "DQN"
ALLOWED_PRIORITIES = (1, 2, 3)

ACTION_LOCAL = 0
ACTION_EDGE = 1
ACTION_CLOUD = 2

REQUIRED_TASK_FIELDS = (
    "id",
    "timestamp",
    "taille",
    "complexite",
    "echeance",
    "priorite",
)

AGENT_CLASSES = {
    "DQN": DQNAgent,
    "PPO": PPOAgent,
}

logger = logging.getLogger("d6.decision_service")


def _parse_iso_timestamp(value: object) -> datetime:
    """Parse un horodatage ISO 8601 UTC et vérifie sa validité."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Le champ 'timestamp' doit être une chaîne ISO 8601 non vide.")
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"Format de 'timestamp' invalide : {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_utc_timestamp() -> str:
    """Retourne l'horodatage courant au format ISO 8601 UTC (millisecondes)."""
    ms = int(time.time() * 1000)
    dt = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ms % 1000:03d}Z"


def _require_number(msg: dict[str, Any], field: str, *, allow_zero: bool = True) -> float:
    """Valide qu'un champ numérique n'est ni booléen, ni NaN/inf, ni négatif."""
    val = msg[field]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Le champ {field!r} doit être un nombre (reçu {type(val).__name__}).")
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"Le champ {field!r} doit être fini (reçu {val!r}).")
    if allow_zero and num < 0.0:
        raise ValueError(f"Le champ {field!r} doit être >= 0 (reçu {num}).")
    if not allow_zero and num <= 0.0:
        raise ValueError(f"Le champ {field!r} doit être > 0 (reçu {num}).")
    return num


def _load_task_normalization(tasks_path: Path) -> dict[str, float]:
    """Lit les maxima de normalisation depuis configs/tasks.yaml."""
    with tasks_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return {
        "data_size_max": float(cfg["data_size"]["max"]),
        "cpu_cycles_max": float(cfg["cpu_cycles"]["max"]),
        "deadline_max": float(cfg["deadline"]["max"]),
        "priority_max": float(max(cfg["priorities"])),
    }


class DecisionService:
    """Logique pure de décision RL : estimation des charges, observation et prédiction."""

    def __init__(
        self,
        model_path: str | Path,
        agent_type: str = DEFAULT_AGENT_TYPE,
        nodes_path: str | Path | None = None,
        tasks_path: str | Path | None = None,
        agent_name: str | None = None,
    ) -> None:
        normalized_type = agent_type.strip().upper()
        if normalized_type not in AGENT_CLASSES:
            raise ValueError(
                f"Type d'agent inconnu : {agent_type!r}. Attendu : {list(AGENT_CLASSES)}."
            )
        self.agent_type = normalized_type
        self.agent_name = agent_name or normalized_type
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Modèle introuvable : {self.model_path}")

        self.nodes_path = Path(nodes_path) if nodes_path is not None else DEFAULT_NODES_PATH
        self.tasks_path = Path(tasks_path) if tasks_path is not None else DEFAULT_TASKS_PATH

        self._norm = _load_task_normalization(self.tasks_path)

        agent_cls = AGENT_CLASSES[self.agent_type]
        self.agent = agent_cls(env=None, device="cpu")
        self.agent.load_model(self.model_path)
        obs_shape = tuple(self.agent.model.observation_space.shape)
        self.obs_dim = int(obs_shape[0])
        if self.obs_dim not in (8, 11):
            raise ValueError(f"Dimension d'observation non supportée : {self.obs_dim} (attendu 8 ou 11).")

        self._last_timestamp: datetime | None = None
        self._last_creation_time: float | None = None
        self._sim_time_s: float = 0.0
        self._link_free_at: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self._last_scenario: str | None = None
        self._last_seed: int | None = None
        self.last_observation: np.ndarray | None = None
        self._live_loads: dict[str, float] | None = None
        self._live_loads_ts: float | None = None
        self.load_ttl_s: float = 5.0
        self._build_nodes()

    def _build_nodes(self) -> None:
        """Construit les nœuds via build_nodes() de P1 pour estimer les charges."""
        nodes = build_nodes(str(self.nodes_path))
        self.local = nodes["local"]
        self.edges = nodes["edge"]
        self.cloud = nodes["cloud"]
        if len(self.edges) != 2:
            raise ValueError("Le service attend exactement 2 nœuds edge dans nodes.yaml.")
        self._all_nodes = [self.local, *self.edges, self.cloud]

    def reset_state(self) -> None:
        """Remet les charges estimées et les liens à zéro et oublie le dernier horodatage."""
        self._build_nodes()
        self._last_timestamp = None
        self._last_creation_time = None
        self._sim_time_s = 0.0
        self._link_free_at = {1: 0.0, 2: 0.0, 3: 0.0}
        self._last_scenario = None
        self._last_seed = None
        self.last_observation = None
        self._live_loads = None
        self._live_loads_ts = None

    def update_node_loads(self, loads: dict[str, float], timestamp: float | None = None) -> None:
        """Met à jour les charges mesurées depuis le cluster (d6/nodes/load)."""
        required = ("load_local", "load_edge_1", "load_edge_2", "load_cloud")
        if not all(k in loads for k in required):
            raise ValueError(f"Charges manquantes dans d6/nodes/load : attendu {required}")
        self._live_loads = {k: float(np.clip(float(loads[k]), 0.0, 0.95)) for k in required}
        self._live_loads_ts = time.monotonic() if timestamp is None else float(timestamp)

    def _current_loads(self) -> tuple[float, float, float, float]:
        """Retourne les 4 charges (mesurées si fraîches, sinon estimées via P1)."""
        if self._live_loads is not None and self._live_loads_ts is not None:
            age = time.monotonic() - self._live_loads_ts
            if 0.0 <= age <= self.load_ttl_s:
                return (
                    self._live_loads["load_local"],
                    self._live_loads["load_edge_1"],
                    self._live_loads["load_edge_2"],
                    self._live_loads["load_cloud"],
                )
        return (
            self.local.current_load,
            self.edges[0].current_load,
            self.edges[1].current_load,
            self.cloud.current_load,
        )

    def _select_node(self, action: int):
        """Retourne le nœud correspondant à l'action (edge = le moins chargé)."""
        if action == ACTION_LOCAL:
            return self.local
        if action == ACTION_EDGE:
            return min(self.edges, key=lambda n: n.current_load)
        if action == ACTION_CLOUD:
            return self.cloud
        raise ValueError(f"Action invalide prédite par le modèle : {action!r}")

    @staticmethod
    def _validate_and_extract(task_msg: object) -> dict[str, Any]:
        """Valide le message d6/tasks/new et extrait les champs typés."""
        if not isinstance(task_msg, dict):
            raise ValueError("Le message de tâche doit être un objet JSON (dict).")

        missing = [field for field in REQUIRED_TASK_FIELDS if field not in task_msg]
        if missing:
            raise ValueError(f"Champs obligatoires manquants : {missing}")

        task_id = task_msg["id"]
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Le champ 'id' doit être une chaîne non vide.")

        ts = _parse_iso_timestamp(task_msg["timestamp"])
        data_size_mbit = _require_number(task_msg, "taille", allow_zero=True)
        cpu_cycles_gcycles = _require_number(task_msg, "complexite", allow_zero=True)
        deadline_ms = _require_number(task_msg, "echeance", allow_zero=False)

        priority_raw = task_msg["priorite"]
        if isinstance(priority_raw, bool) or not isinstance(priority_raw, int):
            raise ValueError("Le champ 'priorite' doit être un entier (1, 2 ou 3).")
        if priority_raw not in ALLOWED_PRIORITIES:
            raise ValueError(
                f"Le champ 'priorite' doit être dans {ALLOWED_PRIORITIES} (reçu {priority_raw})."
            )

        scenario = task_msg.get("scenario")
        if scenario is not None and (not isinstance(scenario, str) or not scenario.strip()):
            raise ValueError("Le champ 'scenario' doit être une chaîne non vide.")

        seed = task_msg.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("Le champ 'seed' doit être un entier.")

        creation_time: float | None = None
        if task_msg.get("creation_time") is not None:
            creation_time = _require_number(task_msg, "creation_time", allow_zero=True)

        return {
            "id": task_id,
            "timestamp": ts,
            "data_size": data_size_mbit,
            "cpu_cycles": cpu_cycles_gcycles,
            "deadline_s": deadline_ms / 1000.0,
            "priority": priority_raw,
            "scenario": scenario,
            "seed": seed,
            "creation_time": creation_time,
        }

    def _build_observation_from_parsed(
        self,
        parsed: dict[str, Any],
        t_now: float | None = None,
    ) -> np.ndarray:
        """Construit le vecteur Box(8,) ou Box(11,) float32 normalisé."""
        load_local, load_edge_1, load_edge_2, load_cloud = self._current_loads()
        base = np.array(
            [
                parsed["data_size"] / self._norm["data_size_max"],
                parsed["cpu_cycles"] / self._norm["cpu_cycles_max"],
                parsed["deadline_s"] / self._norm["deadline_max"],
                parsed["priority"] / self._norm["priority_max"],
                load_local,
                load_edge_1,
                load_edge_2,
                load_cloud,
            ],
            dtype=np.float32,
        )
        base = np.clip(base, 0.0, 1.0)
        if self.obs_dim == 8:
            return base
        t_ref = self._sim_time_s if t_now is None else t_now
        waits = np.array(
            [
                max(0.0, self._link_free_at[3] - t_ref) / LINK_WAIT_NORM_S,
                max(0.0, self._link_free_at[1] - t_ref) / LINK_WAIT_NORM_S,
                max(0.0, self._link_free_at[2] - t_ref) / LINK_WAIT_NORM_S,
            ],
            dtype=np.float32,
        )
        return np.concatenate([base, np.clip(waits, 0.0, 1.0)]).astype(np.float32)

    def build_observation(self, task_msg: dict[str, Any]) -> np.ndarray:
        """Valide `task_msg` et renvoie l'observation normalisée (8,) ou (11,) float32."""
        parsed = self._validate_and_extract(task_msg)
        t_now = parsed["creation_time"] if parsed["creation_time"] is not None else self._sim_time_s
        return self._build_observation_from_parsed(parsed, t_now=t_now)

    def decide(self, task_msg: dict[str, Any]) -> dict[str, str]:
        """Met à jour les charges estimées, prédit l'action et retourne la décision."""
        parsed = self._validate_and_extract(task_msg)

        scenario = parsed["scenario"]
        seed = parsed["seed"]
        if (
            (scenario is not None and self._last_scenario is not None and scenario != self._last_scenario)
            or (seed is not None and self._last_seed is not None and seed != self._last_seed)
        ):
            logger.info(
                "Changement d'épisode détecté (scenario=%r->%r, seed=%r->%r) : reset des charges.",
                self._last_scenario,
                scenario,
                self._last_seed,
                seed,
            )
            self.reset_state()

        current_ts = parsed["timestamp"]
        creation_time = parsed["creation_time"]

        if creation_time is not None:
            if self._last_creation_time is not None:
                if creation_time < self._last_creation_time:
                    logger.warning(
                        "creation_time en recul (%.6f < %.6f) : réinitialisation des charges (nouvel épisode ou désordre).",
                        creation_time,
                        self._last_creation_time,
                    )
                    self.reset_state()
                else:
                    elapsed = creation_time - self._last_creation_time
                    for node in self._all_nodes:
                        node.advance_time(elapsed)
            self._last_creation_time = creation_time
            self._sim_time_s = creation_time
            self._last_timestamp = current_ts
            t_now = creation_time
        else:
            if self._last_timestamp is not None:
                elapsed = max(0.0, (current_ts - self._last_timestamp).total_seconds())
                for node in self._all_nodes:
                    node.advance_time(elapsed)
                self._sim_time_s += elapsed
            self._last_creation_time = None
            self._last_timestamp = current_ts
            t_now = self._sim_time_s

        obs = self._build_observation_from_parsed(parsed, t_now=t_now)
        self.last_observation = obs.copy()
        action = self.agent.select_action(obs)
        if action not in ACTIONS:
            raise ValueError(f"Action invalide prédite : {action!r}")

        chosen_node = self._select_node(action)
        if self.obs_dim == 11 and action != ACTION_LOCAL:
            tx_duration = parsed["data_size"] / float(chosen_node.link.bandwidth)
            self._link_free_at[chosen_node.node_id] = max(t_now, self._link_free_at[chosen_node.node_id]) + tx_duration
        load_delta = parsed["cpu_cycles"] / (chosen_node.cpu_capacity * chosen_node.load_window)
        chosen_node.update_load(load_delta)

        if scenario is not None:
            self._last_scenario = scenario
        if seed is not None:
            self._last_seed = seed

        return {
            "id": parsed["id"],
            "timestamp": _format_utc_timestamp(),
            "cible": ACTIONS[action],
            "agent": self.agent_name,
        }


def _load_messages_for_dry_run(input_path: str | None) -> list[Any]:
    """Lit une liste JSON ou des lignes JSON depuis un fichier ou stdin."""
    if input_path:
        raw = Path(input_path).read_text(encoding="utf-8").strip()
    else:
        raw = sys.stdin.read().strip()

    if not raw:
        return []
    if raw.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError("Le JSON d'entrée doit être une liste d'objets.")
        return data
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def run_dry_run(service: DecisionService, input_path: str | None) -> int:
    """Exécute le service hors-ligne sur un flux de messages JSON."""
    messages = _load_messages_for_dry_run(input_path)
    processed = 0
    for idx, msg in enumerate(messages, start=1):
        try:
            decision = service.decide(msg)
            print(json.dumps(decision, ensure_ascii=False))
            processed += 1
        except Exception as exc:
            logger.warning("Message #%d ignoré (%s)", idx, exc)
    return processed


def run_mqtt(
    service: DecisionService,
    host: str,
    port: int,
    user: str | None,
    password: str | None,
) -> None:
    """Connecte le client paho-mqtt à Mosquitto et traite d6/tasks/new."""
    import paho.mqtt.client as mqtt

    stop_event = threading.Event()

    def _request_stop(signum, _frame) -> None:
        logger.info("Signal %s reçu, arrêt propre du service...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _request_stop)

    try:  # paho-mqtt >= 2.0
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    except AttributeError:  # paho-mqtt 1.x
        client = mqtt.Client()

    if user:
        client.username_pw_set(user, password)
    client.reconnect_delay_set(min_delay=1, max_delay=30)

    def on_connect(cli, _userdata, _flags, reason_code, *_args) -> None:
        if reason_code == 0:
            logger.info("Connecté à Mosquitto (%s:%d), abonnement à %s et %s.", host, port, TOPIC_TASKS, TOPIC_NODE_LOADS)
            cli.subscribe(TOPIC_TASKS, qos=MQTT_QOS)
            cli.subscribe(TOPIC_NODE_LOADS, qos=MQTT_QOS)
        else:
            logger.error("Connexion MQTT refusée (code=%s).", reason_code)

    def on_disconnect(_cli, _userdata, *_args) -> None:
        if not stop_event.is_set():
            logger.warning("Déconnecté du broker MQTT, reconnexion automatique en cours...")

    def on_message(cli, _userdata, msg) -> None:
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            if msg.topic == TOPIC_NODE_LOADS:
                service.update_node_loads(payload)
                return
            decision = service.decide(payload)
            cli.publish(TOPIC_DECISIONS, json.dumps(decision, ensure_ascii=False), qos=MQTT_QOS)
        except Exception as exc:
            logger.warning("Message MQTT invalide sur %s : %s", msg.topic, exc)

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message

    client.connect_async(host, port, keepalive=60)
    client.loop_start()
    try:
        while not stop_event.is_set():
            stop_event.wait(timeout=0.5)
    finally:
        client.loop_stop()
        client.disconnect()
        logger.info("Client MQTT arrêté proprement.")


def parse_args() -> argparse.Namespace:
    """Analyse les arguments CLI avec repli sur les variables d'environnement."""
    parser = argparse.ArgumentParser(description="Service de décision RL D6 (MQTT / dry-run).")
    parser.add_argument("--host", default=os.environ.get("MQTT_HOST", DEFAULT_MQTT_HOST))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("MQTT_PORT", str(DEFAULT_MQTT_PORT)))
    )
    parser.add_argument("--user", default=os.environ.get("MQTT_USER"))
    parser.add_argument("--password", default=os.environ.get("MQTT_PASSWORD"))
    parser.add_argument(
        "--model-path", default=os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH))
    )
    parser.add_argument(
        "--agent", default=os.environ.get("AGENT", DEFAULT_AGENT_TYPE), choices=["DQN", "PPO"]
    )
    parser.add_argument("--agent-name", default=os.environ.get("AGENT_NAME"))
    parser.add_argument("--nodes-path", default=os.environ.get("NODES_PATH"))
    parser.add_argument("--tasks-path", default=os.environ.get("TASKS_PATH"))
    parser.add_argument(
        "--dry-run", action="store_true", help="Lit stdin ou --input et affiche les décisions."
    )
    parser.add_argument("--input", help="Fichier JSON de tâches pour le mode --dry-run.")
    return parser.parse_args()


def main() -> None:
    """Point d'entrée du service de décision."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    service = DecisionService(
        model_path=args.model_path,
        agent_type=args.agent,
        nodes_path=args.nodes_path,
        tasks_path=args.tasks_path,
        agent_name=args.agent_name,
    )
    if args.dry_run:
        run_dry_run(service, args.input)
        return
    run_mqtt(service, args.host, args.port, args.user, args.password)


if __name__ == "__main__":
    main()
