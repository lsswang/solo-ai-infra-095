"""Cell cut-off dispatch centre backed by an embedded relational database.

The centre reads each cell's anode-effect risk from a *snapshot* identifier,
then cross-checks two downstream plant constraints before issuing an order:

* the reserve busbar occupancy lock of the rectifier unit (``busbar_lock``), and
* the alumina hopper level percentage (``alumina_level``).

Decision rules, in priority order
---------------------------------
1. **Stale / frozen snapshot** -- if the snapshot is an old frozen (frozen-in-
   time) record, the centre refuses to act on it and stays at
   ``maintain_supply`` even if the recorded risk is over the red line.  This is
   the "wrongly bound old snapshot" failure mode made safe.
2. **Risk over the red line** -- a fresh snapshot whose risk exceeds
   :data:`RISK_RED_LINE` flips the cell from ``maintain_supply`` to
   ``emergency_cut`` (紧急降流熄灭).
3. **Downstream constraint** -- with risk under the red line, if the busbar is
   locked *or* the alumina hopper is below its alarm floor, the cell is
   ``hold`` (拦停暂缓).  A neighbouring cell with a free busbar and sufficient
   alumina is unaffected and keeps ``maintain_supply``.
4. Otherwise the cell keeps supplying (``maintain_supply``).

Archived orders are immutable: SQLite triggers reject any ``UPDATE`` or
``DELETE`` on the ``dispatch_orders`` table, so the recorded risk, snapshot id
and action can never be rewritten after the fact.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

# Risk at/above which a fresh snapshot demands an emergency cut.
RISK_RED_LINE = 0.90
# Alumina hopper level (percent) below which the cell is held back.
ALUMINA_ALARM_MIN = 10.0

# Dispatch actions.
MAINTAIN_SUPPLY = "maintain_supply"  # 维持供电 / 继续供电
EMERGENCY_CUT = "emergency_cut"      # 紧急降流熄灭
HOLD = "hold"                        # 拦停暂缓

ACTIONS = (MAINTAIN_SUPPLY, EMERGENCY_CUT, HOLD)

# Reason codes recorded alongside each order.
REASON_NOMINAL = "risk_below_red_line"
REASON_RISK_HIGH = "risk_above_red_line"
REASON_STALE_SNAPSHOT = "stale_frozen_snapshot"
REASON_BUSBAR_LOCKED = "busbar_locked"
REASON_ALUMINA_LOW = "alumina_below_alarm"


@dataclass(frozen=True)
class DispatchDecision:
    cell_id: str
    snapshot_id: int
    risk: float
    action: str
    reason: str


_SCHEMA = """
CREATE TABLE IF NOT EXISTS cells (
    cell_id       TEXT PRIMARY KEY,
    busbar_lock   INTEGER NOT NULL DEFAULT 0 CHECK (busbar_lock IN (0, 1)),
    alumina_level REAL    NOT NULL CHECK (alumina_level >= 0.0)
);

CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id INTEGER PRIMARY KEY,
    cell_id     TEXT    NOT NULL REFERENCES cells(cell_id),
    risk        REAL    NOT NULL,
    frozen      INTEGER NOT NULL DEFAULT 0 CHECK (frozen IN (0, 1)),
    created_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS dispatch_orders (
    order_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    cell_id     TEXT    NOT NULL,
    snapshot_id INTEGER NOT NULL,
    risk        REAL    NOT NULL,
    action      TEXT    NOT NULL CHECK (action IN ('maintain_supply', 'emergency_cut', 'hold')),
    reason      TEXT    NOT NULL,
    created_at  TEXT    NOT NULL
);

CREATE TRIGGER IF NOT EXISTS dispatch_orders_no_update
BEFORE UPDATE ON dispatch_orders
BEGIN
    SELECT RAISE(ABORT, 'dispatch_orders are immutable');
END;

CREATE TRIGGER IF NOT EXISTS dispatch_orders_no_delete
BEFORE DELETE ON dispatch_orders
BEGIN
    SELECT RAISE(ABORT, 'dispatch_orders are immutable');
END;
"""


class DispatchCentre:
    """Embedded-SQLite cut-off dispatch centre."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(_SCHEMA)

    # -- factory ------------------------------------------------------------
    @classmethod
    def in_memory(cls) -> "DispatchCentre":
        return cls(sqlite3.connect(":memory:"))

    # -- seeding / fixtures -------------------------------------------------
    def add_cell(self, cell_id: str, *, busbar_lock: bool = False, alumina_level: float = 100.0) -> None:
        self.conn.execute(
            "INSERT INTO cells (cell_id, busbar_lock, alumina_level) VALUES (?, ?, ?)",
            (cell_id, int(bool(busbar_lock)), float(alumina_level)),
        )
        self.conn.commit()

    def set_busbar_lock(self, cell_id: str, locked: bool) -> None:
        self.conn.execute(
            "UPDATE cells SET busbar_lock = ? WHERE cell_id = ?", (int(bool(locked)), cell_id)
        )
        self.conn.commit()

    def set_alumina_level(self, cell_id: str, level: float) -> None:
        if level < 0.0:
            raise ValueError("alumina_level must be >= 0")
        self.conn.execute(
            "UPDATE cells SET alumina_level = ? WHERE cell_id = ?", (float(level), cell_id)
        )
        self.conn.commit()

    def add_snapshot(
        self,
        snapshot_id: int,
        cell_id: str,
        risk: float,
        *,
        frozen: bool = False,
        created_at: str = "2026-01-01T00:00:00Z",
    ) -> None:
        self.conn.execute(
            "INSERT INTO snapshots (snapshot_id, cell_id, risk, frozen, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (int(snapshot_id), cell_id, float(risk), int(bool(frozen)), created_at),
        )
        self.conn.commit()

    # -- core decision ------------------------------------------------------
    def _load_snapshot(self, snapshot_id: int) -> sqlite3.Row:
        row = self.conn.execute(
            "SELECT snapshot_id, cell_id, risk, frozen FROM snapshots WHERE snapshot_id = ?",
            (int(snapshot_id),),
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown snapshot_id {snapshot_id}")
        return row

    def _load_cell(self, cell_id: str) -> sqlite3.Row:
        row = self.conn.execute(
            "SELECT cell_id, busbar_lock, alumina_level FROM cells WHERE cell_id = ?",
            (cell_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown cell_id {cell_id!r}")
        return row

    def decide(self, cell_id: str, snapshot_id: int) -> DispatchDecision:
        """Pure decision for ``cell_id`` bound to ``snapshot_id`` (no archival)."""

        cell = self._load_cell(cell_id)
        snapshot = self._load_snapshot(snapshot_id)
        if snapshot["cell_id"] != cell_id:
            raise ValueError(
                f"snapshot {snapshot_id} belongs to cell {snapshot['cell_id']!r}, not {cell_id!r}"
            )
        risk = float(snapshot["risk"])

        # 1. Stale frozen snapshot: never act on it.
        if snapshot["frozen"]:
            return DispatchDecision(cell_id, snapshot_id, risk, MAINTAIN_SUPPLY, REASON_STALE_SNAPSHOT)

        # 2. Fresh snapshot over the red line: emergency cut.
        if risk >= RISK_RED_LINE:
            return DispatchDecision(cell_id, snapshot_id, risk, EMERGENCY_CUT, REASON_RISK_HIGH)

        # 3. Downstream constraints on an in-limit cell.
        if cell["busbar_lock"]:
            return DispatchDecision(cell_id, snapshot_id, risk, HOLD, REASON_BUSBAR_LOCKED)
        if float(cell["alumina_level"]) < ALUMINA_ALARM_MIN:
            return DispatchDecision(cell_id, snapshot_id, risk, HOLD, REASON_ALUMINA_LOW)

        # 4. Nominal.
        return DispatchDecision(cell_id, snapshot_id, risk, MAINTAIN_SUPPLY, REASON_NOMINAL)

    # -- archival -----------------------------------------------------------
    def dispatch(
        self, cell_id: str, snapshot_id: int, *, created_at: str = "2026-01-01T00:00:00Z"
    ) -> int:
        """Decide and archive an immutable order; return its ``order_id``."""

        decision = self.decide(cell_id, snapshot_id)
        cursor = self.conn.execute(
            "INSERT INTO dispatch_orders (cell_id, snapshot_id, risk, action, reason, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                decision.cell_id,
                decision.snapshot_id,
                decision.risk,
                decision.action,
                decision.reason,
                created_at,
            ),
        )
        self.conn.commit()
        return int(cursor.lastrowid)

    def get_order(self, order_id: int) -> sqlite3.Row:
        row = self.conn.execute(
            "SELECT order_id, cell_id, snapshot_id, risk, action, reason, created_at"
            " FROM dispatch_orders WHERE order_id = ?",
            (int(order_id),),
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown order_id {order_id}")
        return row

    def orders_for_cell(self, cell_id: str) -> list:
        return self.conn.execute(
            "SELECT order_id, cell_id, snapshot_id, risk, action, reason, created_at"
            " FROM dispatch_orders WHERE cell_id = ? ORDER BY order_id",
            (cell_id,),
        ).fetchall()

    def close(self) -> None:
        self.conn.close()


__all__ = [
    "RISK_RED_LINE",
    "ALUMINA_ALARM_MIN",
    "MAINTAIN_SUPPLY",
    "EMERGENCY_CUT",
    "HOLD",
    "ACTIONS",
    "REASON_NOMINAL",
    "REASON_RISK_HIGH",
    "REASON_STALE_SNAPSHOT",
    "REASON_BUSBAR_LOCKED",
    "REASON_ALUMINA_LOW",
    "DispatchDecision",
    "DispatchCentre",
]
