"""Append-only audit trail: every agent step, input digest, decision, rule and cost."""
from __future__ import annotations

import json
import threading
import time


class Audit:
    def __init__(self, note_id: str):
        self.note_id = note_id
        self.events: list[dict] = []
        self._lock = threading.Lock()
        self._t0 = time.time()

    def log(self, agent: str, action: str, **data):
        with self._lock:
            self.events.append({"t": round(time.time() - self._t0, 3), "note_id": self.note_id,
                                "agent": agent, "action": action, **_jsonable(data)})

    def write(self, path: str):
        with open(path, "w") as f:
            for e in self.events:
                f.write(json.dumps(e, default=str) + "\n")


def _jsonable(d):
    return json.loads(json.dumps(d, default=lambda o: getattr(o, "__dict__", str(o))))
