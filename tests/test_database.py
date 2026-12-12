"""Database gate: embedded-relational dispatch centre behaviour and immutability."""

from __future__ import annotations

import sqlite3

import pytest

from electrolysis.scheduler import (
    ALUMINA_ALARM_MIN,
    EMERGENCY_CUT,
    HOLD,
    MAINTAIN_SUPPLY,
    REASON_BUSBAR_LOCKED,
    REASON_ALUMINA_LOW,
    REASON_NOMINAL,
    REASON_RISK_HIGH,
    REASON_STALE_SNAPSHOT,
    RISK_RED_LINE,
    DispatchCentre,
)

HIGH_RISK = RISK_RED_LINE + 0.05
LOW_RISK = RISK_RED_LINE - 0.40


@pytest.fixture()
def centre():
    c = DispatchCentre.in_memory()
    c.add_cell("cell-A", busbar_lock=False, alumina_level=80.0)
    c.add_cell("cell-B", busbar_lock=False, alumina_level=80.0)
    yield c
    c.close()


# 1. Upstream risk rise -> emergency cut.
def test_upstream_risk_rise_triggers_emergency_cut(centre):
    centre.add_snapshot(100, "cell-A", LOW_RISK)
    assert centre.decide("cell-A", 100).action == MAINTAIN_SUPPLY

    centre.add_snapshot(101, "cell-A", HIGH_RISK)
    decision = centre.decide("cell-A", 101)
    assert decision.action == EMERGENCY_CUT
    assert decision.reason == REASON_RISK_HIGH
    assert decision.risk == pytest.approx(HIGH_RISK)


# 2. Wrongly bound old frozen snapshot -> still maintain supply.
def test_stale_frozen_snapshot_stays_maintain(centre):
    centre.add_snapshot(200, "cell-A", HIGH_RISK, frozen=True)
    decision = centre.decide("cell-A", 200)
    assert decision.action == MAINTAIN_SUPPLY
    assert decision.reason == REASON_STALE_SNAPSHOT


# 3. Busbar locked (risk in limit) -> hold.
def test_busbar_lock_holds_cell(centre):
    centre.add_snapshot(300, "cell-A", LOW_RISK)
    centre.set_busbar_lock("cell-A", True)
    decision = centre.decide("cell-A", 300)
    assert decision.action == HOLD
    assert decision.reason == REASON_BUSBAR_LOCKED


# 4. Alumina hopper below alarm floor (risk in limit) -> hold.
def test_alumina_low_holds_cell(centre):
    centre.add_snapshot(400, "cell-A", LOW_RISK)
    centre.set_alumina_level("cell-A", ALUMINA_ALARM_MIN - 0.5)
    decision = centre.decide("cell-A", 400)
    assert decision.action == HOLD
    assert decision.reason == REASON_ALUMINA_LOW


# 5. Neighbour with free busbar and full hopper keeps supplying while the
#    constrained cell is held.
def test_neighbour_cell_unaffected(centre):
    centre.add_snapshot(500, "cell-A", LOW_RISK)
    centre.add_snapshot(501, "cell-B", LOW_RISK)
    centre.set_busbar_lock("cell-A", True)
    centre.set_alumina_level("cell-B", 55.0)

    assert centre.decide("cell-A", 500).action == HOLD
    neighbour = centre.decide("cell-B", 501)
    assert neighbour.action == MAINTAIN_SUPPLY
    assert neighbour.reason == REASON_NOMINAL


# 6. Archived orders are immutable by id.
def test_archived_orders_are_immutable(centre):
    centre.add_snapshot(600, "cell-A", HIGH_RISK)
    order_id = centre.dispatch("cell-A", 600)
    row = centre.get_order(order_id)
    assert row["action"] == EMERGENCY_CUT
    assert row["snapshot_id"] == 600
    assert row["risk"] == pytest.approx(HIGH_RISK)

    with pytest.raises(sqlite3.IntegrityError):
        centre.conn.execute("UPDATE dispatch_orders SET action='maintain_supply' WHERE order_id=?", (order_id,))
        centre.conn.commit()

    with pytest.raises(sqlite3.IntegrityError):
        centre.conn.execute("DELETE FROM dispatch_orders WHERE order_id=?", (order_id,))
        centre.conn.commit()

    # The row is unchanged after the rejected mutations.
    again = centre.get_order(order_id)
    assert again["action"] == EMERGENCY_CUT
    assert again["snapshot_id"] == 600


def test_order_history_traceable_by_id(centre):
    centre.add_snapshot(700, "cell-A", LOW_RISK)
    centre.add_snapshot(701, "cell-A", HIGH_RISK)
    first = centre.dispatch("cell-A", 700)
    second = centre.dispatch("cell-A", 701)
    history = centre.orders_for_cell("cell-A")
    assert [r["order_id"] for r in history] == [first, second]
    assert [r["action"] for r in history] == [MAINTAIN_SUPPLY, EMERGENCY_CUT]
    assert [r["snapshot_id"] for r in history] == [700, 701]


def test_snapshot_must_belong_to_cell(centre):
    centre.add_snapshot(800, "cell-B", HIGH_RISK)
    with pytest.raises(ValueError):
        centre.decide("cell-A", 800)


def test_unknown_snapshot_and_cell_raise(centre):
    with pytest.raises(KeyError):
        centre.decide("cell-A", 9999)
    with pytest.raises(KeyError):
        centre.decide("cell-Z", 9999)
