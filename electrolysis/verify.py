"""End-to-end verification of the three independent delivery gates.

Run ``python -m electrolysis.verify`` (or ``python scripts/verify.py``) to
execute the numeric, database and performance gates and print a pass/fail
report.  Each gate is independent; failures in one do not mask the others.
"""

from __future__ import annotations

import math
import sys
import traceback
from dataclasses import dataclass, field
from typing import Callable, Dict, List

import torch
from torch import nn

from .benchmark import run_benchmark
from .engine import (
    VALID_STRATEGIES,
    LossScaler,
    MixedPrecisionEngine,
    capture_state,
    states_identical,
)
from .models import AnodeRiskNet, build_voltage_dataset
from .optim import AdamFP32
from .replay import RISK_RED_LINE, replay_missed_detection
from .scheduler import (
    ALUMINA_ALARM_MIN,
    EMERGENCY_CUT,
    HOLD,
    MAINTAIN_SUPPLY,
    RISK_RED_LINE as DB_RED_LINE,
    DispatchCentre,
)


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class GateReport:
    gate: str
    checks: List[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)


def _pin():
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)


def _stream(seed=5, steps=12, batch=16):
    features, targets, _ = build_voltage_dataset(seed=seed)
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(steps):
        idx = torch.randint(0, features.shape[0], (batch,), generator=g)
        out.append((features[idx], targets[idx]))
    return out


def _engine(strategy, seed=3, lr=0.03, growth=4, scale=2.0 ** 8):
    torch.manual_seed(seed)
    model = AnodeRiskNet()
    opt = AdamFP32(model.parameters(), lr=lr)
    engine = MixedPrecisionEngine(
        model,
        opt,
        nn.functional.binary_cross_entropy_with_logits,
        LossScaler(init_scale=scale, growth_interval=growth),
        strategy=strategy,
    )
    return model, opt, engine


# ---------------------------------------------------------------------------
def _numeric_gate() -> GateReport:
    _pin()
    report = GateReport("numeric")

    # Zero drift across both strategies and both fault directions.
    drift_ok = True
    detail = []
    for strategy in VALID_STRATEGIES:
        for fault in ("forward", "backward"):
            model, opt, engine = _engine(strategy)
            stream = _stream()
            for f, t in stream[:3]:
                engine.step(f, t)
            before = capture_state(opt, list(model.parameters()))
            scale_before = engine.scaler.scale
            res = engine.step(*stream[3], fault=fault)
            after = capture_state(opt, list(model.parameters()))
            ok = (
                res.applied is False
                and states_identical(before, after)
                and all(p.grad is None for p in model.parameters())
                and math.isclose(engine.scaler.scale, scale_before * 0.5)
                and engine.scaler.healthy_streak == 0
            )
            drift_ok &= ok
            detail.append(f"{strategy}/{fault}:{'ok' if ok else 'FAIL'}")
    report.checks.append(Check("anomaly zero-drift (weights+moments+step)", drift_ok, " ".join(detail)))

    # Bit-exact healthy trajectory vs pure reference.
    traj_ok = True
    for strategy in VALID_STRATEGIES:
        stream = _stream(steps=16)
        spikes = {4, 9}
        model, opt, engine = _engine(strategy)
        for i, (f, t) in enumerate(stream):
            engine.step(f, t, fault="backward" if i in spikes else None)
        torch.manual_seed(3)
        rm = AnodeRiskNet()
        ro = AdamFP32(rm.parameters(), lr=0.03)
        for i, (f, t) in enumerate(stream):
            if i in spikes:
                continue
            ro.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                loss = nn.functional.binary_cross_entropy_with_logits(rm(f), t)
            loss.backward()
            ro.step()
            ro.zero_grad(set_to_none=True)
        same = (
            all(torch.equal(a, b) for a, b in zip(model.parameters(), rm.parameters()))
            and all(torch.equal(a, b) for a, b in zip(opt.exp_avg, ro.exp_avg))
            and all(torch.equal(a, b) for a, b in zip(opt.exp_avg_sq, ro.exp_avg_sq))
            and opt.step_count == ro.step_count
        )
        traj_ok &= same
    report.checks.append(Check("healthy trajectory bit-exact vs reference", traj_ok))

    # Scale recovery without false alarms.
    rec_ok = True
    for strategy in VALID_STRATEGIES:
        model, opt, engine = _engine(strategy, growth=4, scale=2.0 ** 6)
        stream = _stream(steps=12)
        engine.step(*stream[0], fault="backward")
        grew = False
        for f, t in stream[1:]:
            if engine.step(f, t).scaled_up:
                grew = True
        rec_ok &= grew and len(engine.anomalies) == 1
    report.checks.append(Check("loss-scale recovery after healthy streak", rec_ok))

    # Legacy missed-detection replay.
    replay = replay_missed_detection()
    replay_ok = (
        replay.atomic_alerts
        and not replay.legacy_alerts
        and replay.missed_detection
        and replay.atomic_final >= RISK_RED_LINE
        and replay.legacy_final < RISK_RED_LINE
    )
    report.checks.append(
        Check(
            "legacy missed-detection replay",
            replay_ok,
            f"atomic={replay.atomic_final:.3f} legacy={replay.legacy_final:.3f}",
        )
    )
    return report


# ---------------------------------------------------------------------------
def _database_gate() -> GateReport:
    report = GateReport("database")
    c = DispatchCentre.in_memory()
    try:
        c.add_cell("cell-A", busbar_lock=False, alumina_level=80.0)
        c.add_cell("cell-B", busbar_lock=False, alumina_level=80.0)
        low = DB_RED_LINE - 0.4
        high = DB_RED_LINE + 0.05

        # upstream risk rise
        c.add_snapshot(1, "cell-A", low)
        before = c.decide("cell-A", 1).action
        c.add_snapshot(2, "cell-A", high)
        after = c.decide("cell-A", 2).action
        report.checks.append(
            Check("upstream risk rise -> emergency cut", before == MAINTAIN_SUPPLY and after == EMERGENCY_CUT,
                  f"{before}->{after}")
        )

        # stale frozen snapshot
        c.add_snapshot(3, "cell-A", high, frozen=True)
        stale = c.decide("cell-A", 3).action
        report.checks.append(Check("stale frozen snapshot -> maintain", stale == MAINTAIN_SUPPLY, stale))

        # busbar lock
        c.add_snapshot(4, "cell-A", low)
        c.set_busbar_lock("cell-A", True)
        locked = c.decide("cell-A", 4).action
        c.set_busbar_lock("cell-A", False)
        report.checks.append(Check("busbar locked -> hold", locked == HOLD, locked))

        # alumina low
        c.set_alumina_level("cell-A", ALUMINA_ALARM_MIN - 1.0)
        low_alumina = c.decide("cell-A", 4).action
        c.set_alumina_level("cell-A", 80.0)
        report.checks.append(Check("alumina below alarm -> hold", low_alumina == HOLD, low_alumina))

        # neighbour unaffected
        c.add_snapshot(5, "cell-B", low)
        c.set_busbar_lock("cell-A", True)
        a_hold = c.decide("cell-A", 4).action
        b_pass = c.decide("cell-B", 5).action
        c.set_busbar_lock("cell-A", False)
        report.checks.append(
            Check("neighbour cell passes while constrained cell held",
                  a_hold == HOLD and b_pass == MAINTAIN_SUPPLY, f"A={a_hold} B={b_pass}")
        )

        # immutable archive
        oid = c.dispatch("cell-A", 2)
        row = c.get_order(oid)
        immutable_ok = row["action"] == EMERGENCY_CUT and row["snapshot_id"] == 2
        import sqlite3

        try:
            c.conn.execute("UPDATE dispatch_orders SET action='hold' WHERE order_id=?", (oid,))
            c.conn.commit()
            immutable_ok = False
        except sqlite3.IntegrityError:
            pass
        try:
            c.conn.execute("DELETE FROM dispatch_orders WHERE order_id=?", (oid,))
            c.conn.commit()
            immutable_ok = False
        except sqlite3.IntegrityError:
            pass
        again = c.get_order(oid)
        immutable_ok &= again["action"] == EMERGENCY_CUT and again["snapshot_id"] == 2
        report.checks.append(Check("archived orders immutable by id", immutable_ok))
    finally:
        c.close()
    return report


# ---------------------------------------------------------------------------
def _performance_gate() -> GateReport:
    _pin()
    report = GateReport("performance")
    result = run_benchmark()
    report.checks.append(
        Check("160-step engine under time budget", result.within_time_budget, f"{result.engine_ms:.1f} ms")
    )
    report.checks.append(
        Check("faster than per-step full-serialisation baseline",
              result.faster_than_baseline,
              f"engine={result.engine_ms:.1f} ms baseline={result.baseline_ms:.1f} ms "
              f"({result.speedup:.2f}x)")
    )
    report.checks.append(
        Check("peak RSS under memory budget", result.within_memory_budget, f"{result.peak_rss_mb:.1f} MB")
    )
    return report


_GATES: Dict[str, Callable[[], GateReport]] = {
    "numeric": _numeric_gate,
    "database": _database_gate,
    "performance": _performance_gate,
}


def run_all() -> List[GateReport]:
    reports = []
    for name, fn in _GATES.items():
        try:
            reports.append(fn())
        except Exception:  # noqa: BLE001 - surface the failure, don't mask other gates
            tb = traceback.format_exc()
            reports.append(GateReport(name, [Check(f"{name} gate crashed", False, tb)]))
    return reports


def main() -> int:
    reports = run_all()
    all_passed = True
    for rep in reports:
        status = "PASS" if rep.passed else "FAIL"
        print(f"[{status}] {rep.gate} gate")
        for chk in rep.checks:
            mark = "  ok " if chk.passed else "  XX "
            line = f"{mark}{chk.name}"
            if chk.detail:
                line += f"  ({chk.detail})"
            print(line)
        print()
        all_passed &= rep.passed
    print("ALL GATES PASSED" if all_passed else "SOME GATES FAILED")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
