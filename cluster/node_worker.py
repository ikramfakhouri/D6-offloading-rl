"""File d'attente FIFO et modèle de congestion P1 pour les nœuds du cluster k3d.

Reproduit exactement les équations de ``env/nodes.py`` et ``configs/nodes.yaml`` :
- décroissance exponentielle : ``load *= exp(-load_decay_rate * dt)``
- temps de calcul : ``cycles / (cpu_capacity * (1.0 - current_load))``
- hausse de charge : ``min(max_load, max(0.0, load + cycles / (cpu_capacity * load_window)))``
"""

from __future__ import annotations

import json
import math
import os
import queue
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse


@dataclass
class TaskExecutionRecord:
    """Enregistrement détaillé d'une tâche exécutée dans la file d'un nœud."""

    task_id: str
    cycles: float
    load_before: float
    load_after: float
    arrival_time: float
    queue_entry_time: float
    execution_start_time: float
    completion_time: float
    wait_time_s: float
    compute_time_s: float
    total_time_s: float


class NodeQueue:
    """File d'attente FIFO avec congestion P1 pour un nœud (Local, Edge ou Cloud)."""

    def __init__(
        self,
        node_name: str,
        role: str,
        cpu_capacity: float,
        load_window: float = 1.0,
        load_decay_rate: float = 0.5,
        max_load: float = 0.95,
        time_scale: float = 1.0,
        simulate_sleep: bool = True,
    ) -> None:
        self.node_name = node_name
        self.role = role
        self.cpu_capacity = float(cpu_capacity)
        self.load_window = float(load_window)
        self.load_decay_rate = float(load_decay_rate)
        self.max_load = float(max_load)
        self.time_scale = float(time_scale)
        self.simulate_sleep = simulate_sleep

        self._lock = threading.Lock()
        self._current_load = 0.0
        self._last_update = time.monotonic()
        self._sim_clock: float | None = None
        self._pending_cycles = 0.0
        self._active_task: str | None = None

        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._worker = threading.Thread(target=self._run_loop, daemon=True)
        self._worker.start()

    def _decay_locked(self, now: float) -> None:
        """Applique la décroissance exponentielle P1 jusqu'à l'instant `now`."""
        dt = max(0.0, now - self._last_update)
        if dt > 0.0:
            self._current_load *= math.exp(-self.load_decay_rate * dt)
            self._last_update = now

    def get_load(self, now: float | None = None) -> float:
        """Retourne la charge courante après décroissance."""
        with self._lock:
            t = time.monotonic() if now is None else now
            self._decay_locked(t)
            return self._current_load

    def advance_time(self, dt: float) -> float:
        """Fait avancer l'horloge interne de `dt` secondes (utile en tests déterministes)."""
        with self._lock:
            self._current_load *= math.exp(-self.load_decay_rate * max(0.0, dt))
            self._last_update += max(0.0, dt)
            return self._current_load

    def status(self) -> dict[str, Any]:
        """Retourne l'état instantané du nœud (charge, file d'attente, capacité)."""
        with self._lock:
            self._decay_locked(time.monotonic())
            return {
                "status": "ok",
                "role": self.role,
                "node": self.node_name,
                "capacity": self.cpu_capacity,
                "current_load": round(self._current_load, 6),
                "queue_length": self._queue.qsize(),
                "pending_cycles": round(self._pending_cycles, 6),
                "active_task": self._active_task,
                "timestamp": time.time(),
            }

    def submit(
        self,
        cycles: float,
        task_id: str = "task",
        arrival_time: float | None = None,
    ) -> TaskExecutionRecord:
        """Ajoute une tâche dans la file FIFO et attend la fin de son exécution."""
        cycles = float(cycles)
        t_arr = time.monotonic() if arrival_time is None else float(arrival_time)
        done_event = threading.Event()
        holder: dict[str, TaskExecutionRecord] = {}

        with self._lock:
            self._pending_cycles += cycles
            q_entry = time.monotonic()

        self._queue.put(
            {
                "task_id": task_id,
                "cycles": cycles,
                "arrival_time": t_arr,
                "queue_entry_time": q_entry,
                "event": done_event,
                "holder": holder,
            }
        )
        done_event.wait()
        return holder["record"]

    def _run_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break

            cycles = item["cycles"]
            task_id = item["task_id"]
            with self._lock:
                start_t = time.monotonic()
                self._active_task = task_id
                self._decay_locked(start_t)
                load_before = self._current_load
                available = self.cpu_capacity * (1.0 - load_before)
                compute_time_s = cycles / available if cycles > 0 else 0.0

                delta = cycles / (self.cpu_capacity * self.load_window)
                self._current_load = min(self.max_load, max(0.0, self._current_load + delta))
                load_after = self._current_load
                self._last_update = start_t

            if self.simulate_sleep and compute_time_s > 0:
                time.sleep(compute_time_s / max(self.time_scale, 1e-6))

            end_t = time.monotonic()
            with self._lock:
                self._pending_cycles = max(0.0, self._pending_cycles - cycles)
                self._active_task = None

            wait_time_s = max(0.0, start_t - item["queue_entry_time"])
            record = TaskExecutionRecord(
                task_id=task_id,
                cycles=cycles,
                load_before=load_before,
                load_after=load_after,
                arrival_time=item["arrival_time"],
                queue_entry_time=item["queue_entry_time"],
                execution_start_time=start_t,
                completion_time=end_t,
                wait_time_s=wait_time_s,
                compute_time_s=compute_time_s,
                total_time_s=wait_time_s + compute_time_s,
            )
            item["holder"]["record"] = record
            item["event"].set()
            self._queue.task_done()

    def close(self) -> None:
        """Arrête proprement le thread de traitement."""
        self._queue.put(None)
        self._worker.join(timeout=2.0)


def serve_http(
    host: str = "0.0.0.0",
    port: int = 8080,
    node_queue: NodeQueue | None = None,
) -> None:
    """Lance le serveur HTTP du nœud avec file FIFO et suivi de charge."""
    nq = node_queue or NodeQueue(
        node_name=os.environ.get("NODE_NAME", "worker"),
        role=os.environ.get("NODE_ROLE", "edge"),
        cpu_capacity=float(os.environ.get("CAPACITY_GCYCLES_S", "8")),
        load_window=float(os.environ.get("LOAD_WINDOW", "1.0")),
        load_decay_rate=float(os.environ.get("LOAD_DECAY_RATE", "0.5")),
        max_load=float(os.environ.get("MAX_LOAD", "0.95")),
    )

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self._reply(200, nq.status())

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            received = 0
            while received < length:
                chunk = self.rfile.read(min(65536, length - received))
                if not chunk:
                    break
                received += len(chunk)
            query = parse_qs(urlparse(self.path).query)
            cycles = float(query.get("cycles", ["0"])[0])
            task_id = query.get("task_id", ["task"])[0]
            rec = nq.submit(cycles=cycles, task_id=task_id)
            self._reply(
                200,
                {
                    "role": nq.role,
                    "node": nq.node_name,
                    "task_id": rec.task_id,
                    "bytes": received,
                    "cycles": rec.cycles,
                    "capacity": nq.cpu_capacity,
                    "load_before": round(rec.load_before, 6),
                    "load_after": round(rec.load_after, 6),
                    "wait_ms": round(rec.wait_time_s * 1000.0, 3),
                    "compute_ms": round(rec.compute_time_s * 1000.0, 3),
                    "server_ms": round(rec.total_time_s * 1000.0, 3),
                },
            )

        def log_message(self, *args: Any) -> None:
            pass

    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    serve_http()
