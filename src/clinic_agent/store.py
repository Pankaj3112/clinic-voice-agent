"""Per-call state and the audit log, in SQLite (one file; Postgres would be a config change).

Per-call state is what makes the safety rules work: which patient this call is verified as, which
appointment and slot labels (A1, S1...) the agent was shown, and what each label really points to.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    call_id TEXT PRIMARY KEY,
    started_at REAL,
    patient_id TEXT,              -- set only by a successful verification
    patient_first_name TEXT,
    verify_failures INTEGER DEFAULT 0,
    needs_phone INTEGER DEFAULT 0,
    ended_at REAL
);
CREATE TABLE IF NOT EXISTS labels (
    call_id TEXT, label TEXT, kind TEXT, ref TEXT, data TEXT, created_at REAL,
    PRIMARY KEY (call_id, label)
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at REAL, call_id TEXT, tool TEXT, args TEXT, result TEXT, status TEXT, ms INTEGER
);
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at REAL, call_id TEXT, kind TEXT, reason TEXT, summary TEXT, patient_id TEXT, done INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS transcript (
    id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL, call_id TEXT, role TEXT, text TEXT
);
-- Other per-call facts set by tools, e.g. a new patient's details before they are registered, the insurance check.
CREATE TABLE IF NOT EXISTS call_state (
    call_id TEXT, key TEXT, value TEXT, PRIMARY KEY (call_id, key)
);
"""
MIGRATIONS = ["ALTER TABLE tasks ADD COLUMN urgent INTEGER DEFAULT 0"]


class Store:
    def __init__(self, path: Path = config.DB_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        for m in MIGRATIONS:  # databases created before a column existed
            try:
                self.db.execute(m)
            except sqlite3.OperationalError:
                pass  # already applied
        self.lock = threading.Lock()

    def _x(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self.lock:
            return self.db.execute(sql, args)

    # ---- calls ---------------------------------------------------------------------------------
    def start_call(self, call_id: str) -> None:
        self._x("INSERT OR IGNORE INTO calls (call_id, started_at) VALUES (?, ?)", (call_id, time.time()))

    def end_call(self, call_id: str) -> None:
        self._x("UPDATE calls SET ended_at=? WHERE call_id=?", (time.time(), call_id))

    def call(self, call_id: str) -> dict | None:
        r = self._x("SELECT * FROM calls WHERE call_id=?", (call_id,)).fetchone()
        return dict(r) if r else None

    def set_verified(self, call_id: str, patient_id: str, first_name: str) -> None:
        self._x(
            "UPDATE calls SET patient_id=?, patient_first_name=?, needs_phone=0 WHERE call_id=?",
            (patient_id, first_name, call_id),
        )

    def add_verify_failure(self, call_id: str) -> int:
        self._x("UPDATE calls SET verify_failures = verify_failures + 1 WHERE call_id=?", (call_id,))
        return self.call(call_id)["verify_failures"]

    def set_needs_phone(self, call_id: str, flag: bool) -> None:
        self._x("UPDATE calls SET needs_phone=? WHERE call_id=?", (int(flag), call_id))

    def set_state(self, call_id: str, key: str, value) -> None:
        self._x("INSERT OR REPLACE INTO call_state VALUES (?, ?, ?)", (call_id, key, json.dumps(value, default=str)))

    def state(self, call_id: str, key: str, default=None):
        r = self._x("SELECT value FROM call_state WHERE call_id=? AND key=?", (call_id, key)).fetchone()
        return json.loads(r[0]) if r else default

    # ---- labels (A1 = appointment, S1 = slot) ----------------------------------------------------
    def put_label(self, call_id: str, prefix: str, kind: str, ref: str, data: dict) -> str:
        """Same object -> same label within a call; new objects get the next number."""
        row = self._x("SELECT label FROM labels WHERE call_id=? AND kind=? AND ref=?", (call_id, kind, ref)).fetchone()
        if row:
            self._x(
                "UPDATE labels SET data=? WHERE call_id=? AND label=?", (json.dumps(data, default=str), call_id, row[0])
            )
            return row[0]
        n = self._x("SELECT COUNT(*) FROM labels WHERE call_id=? AND kind=?", (call_id, kind)).fetchone()[0] + 1
        label = f"{prefix}{n}"
        self._x(
            "INSERT INTO labels VALUES (?, ?, ?, ?, ?, ?)",
            (call_id, label, kind, ref, json.dumps(data, default=str), time.time()),
        )
        return label

    def label(self, call_id: str, label: str) -> dict | None:
        r = self._x("SELECT * FROM labels WHERE call_id=? AND label=?", (call_id, label.strip().upper())).fetchone()
        if not r:
            return None
        d = dict(r)
        d["data"] = json.loads(d["data"])
        return d

    def labels(self, call_id: str, kind: str) -> list[dict]:
        rows = self._x("SELECT * FROM labels WHERE call_id=? AND kind=?", (call_id, kind)).fetchall()
        return [{**dict(r), "data": json.loads(r["data"])} for r in rows]

    def yes_used(self, call_id: str, turn: str) -> bool:
        return (
            self._x("SELECT 1 FROM labels WHERE call_id=? AND kind='yes' AND ref=?", (call_id, turn)).fetchone()
            is not None
        )

    def mark_yes(self, call_id: str, turn: str, action: str) -> None:
        self._x(
            "INSERT OR IGNORE INTO labels VALUES (?, ?, 'yes', ?, ?, ?)",
            (call_id, f"YES-{turn}", turn, json.dumps({"action": action}), time.time()),
        )

    # ---- audit, tasks, transcript ----------------------------------------------------------------
    def audit(self, call_id: str, tool: str, args: dict, result: dict, ms: int) -> None:
        self._x(
            "INSERT INTO audit (at, call_id, tool, args, result, status, ms) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                time.time(),
                call_id,
                tool,
                json.dumps(args, default=str),
                json.dumps(result, default=str),
                str(result.get("status", "")),
                ms,
            ),
        )

    def audit_log(self, call_id: str | None = None, limit: int = 100) -> list[dict]:
        if call_id:
            rows = self._x("SELECT * FROM audit WHERE call_id=? ORDER BY id DESC LIMIT ?", (call_id, limit))
        else:
            rows = self._x("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,))
        out = []
        for r in rows.fetchall():
            d = dict(r)
            d["args"], d["result"] = json.loads(d["args"]), json.loads(d["result"])
            out.append(d)
        return out

    def add_task(
        self, call_id: str, kind: str, reason: str, summary: str, patient_id: str | None, urgent: bool = False
    ) -> int:
        cur = self._x(
            "INSERT INTO tasks (at, call_id, kind, reason, summary, patient_id, urgent) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (time.time(), call_id, kind, reason, summary, patient_id, int(urgent)),
        )
        return cur.lastrowid

    def update_task(self, task_id: int, more: str, urgent: bool) -> None:
        """Same request again on the same call: add the new detail to the task instead of a duplicate."""
        self._x(
            "UPDATE tasks SET summary = summary || ' ' || ?, urgent = MAX(urgent, ?) WHERE id=?",
            (more, int(urgent), task_id),
        )

    def call_tasks(self, call_id: str) -> list[dict]:
        return [dict(r) for r in self._x("SELECT * FROM tasks WHERE call_id=? ORDER BY id", (call_id,)).fetchall()]

    def tasks(self, limit: int = 50) -> list[dict]:
        return [dict(r) for r in self._x("SELECT * FROM tasks ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]

    def add_transcript(self, call_id: str, role: str, text: str) -> None:
        self._x(
            "INSERT INTO transcript (at, call_id, role, text) VALUES (?, ?, ?, ?)", (time.time(), call_id, role, text)
        )

    def transcript(self, call_id: str) -> list[dict]:
        return [dict(r) for r in self._x("SELECT * FROM transcript WHERE call_id=? ORDER BY id", (call_id,)).fetchall()]

    def latest_call(self) -> str | None:
        r = self._x("SELECT call_id FROM calls ORDER BY started_at DESC LIMIT 1").fetchone()
        return r[0] if r else None
