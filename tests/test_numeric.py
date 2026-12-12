"""Numeric gate: atomic rollback, bit-exact healthy trajectory, scale recovery,
and the legacy missed-detection replay."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from electrolysis.engine import (
    VALID_STRATEGIES,
    LossScaler,
    MixedPrecisionEngine,
    capture_state,
    states_identical,
)
from electrolysis.models import AnodeRiskNet, build_voltage_dataset
from electrolysis.optim import AdamFP32, as_state_optimizer
from electrolysis.replay import RISK_RED_LINE, replay_missed_detection


def _pin():
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)


def _stream(seed: int = 5, steps: int = 12, batch: int = 16):
    features, targets, _ = build_voltage_dataset(seed=seed)
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(steps):
        idx = torch.randint(0, features.shape[0], (batch,), generator=g)
        out.append((features[idx], targets[idx]))
    return out


def _make_engine(strategy: str, seed: int = 3, lr: float = 0.03, growth: int = 4, scale: float = 2.0 ** 8):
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
# Gate 1a: an anomalous step leaves weights, moments and step count untouched.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("strategy", VALID_STRATEGIES)
@pytest.mark.parametrize("fault", ["forward", "backward"])
def test_anomaly_step_zero_drift(strategy, fault):
    _pin()
    model, opt, engine = _make_engine(strategy)
    stream = _stream()

    # Warm up a few healthy steps so the state is non-trivial.
    for feat, tgt in stream[:3]:
        engine.step(feat, tgt)

    before = capture_state(opt, list(model.parameters()))
    scale_before = engine.scaler.scale

    result = engine.step(*stream[3], fault=fault)

    after = capture_state(opt, list(model.parameters()))
    assert result.applied is False
    assert result.anomaly in ("forward_overflow", "backward_overflow")
    # Bit-for-bit zero drift of every weight, both moments, and the step count.
    assert states_identical(before, after)
    # Dirty gradient was cleared.
    assert all(p.grad is None for p in model.parameters())
    # Loss scale halved and healthy streak reset.
    assert math.isclose(engine.scaler.scale, scale_before * 0.5)
    assert engine.scaler.healthy_streak == 0


@pytest.mark.parametrize("strategy", VALID_STRATEGIES)
def test_repeated_anomalies_keep_zero_drift(strategy):
    _pin()
    model, opt, engine = _make_engine(strategy)
    stream = _stream()
    engine.step(*stream[0])
    baseline = capture_state(opt, list(model.parameters()))
    for _ in range(4):
        engine.step(*stream[1], fault="backward")
    assert states_identical(baseline, capture_state(opt, list(model.parameters())))


# ---------------------------------------------------------------------------
# Gate 1b: healthy trajectory exactly matches a scale-free reference run that
# simply skips the anomalous iterations.
# ---------------------------------------------------------------------------
def _reference_run(stream, spike_indices, seed=3, lr=0.03):
    """Pure reference: skip anomalous steps entirely, unscale exactly (scale 1)."""

    torch.manual_seed(seed)
    model = AnodeRiskNet()
    opt = AdamFP32(model.parameters(), lr=lr)
    loss_fn = nn.functional.binary_cross_entropy_with_logits
    for i, (feat, tgt) in enumerate(stream):
        if i in spike_indices:
            continue
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            logits = model(feat)
            loss = loss_fn(logits, tgt)
        loss.backward()
        # scale == 1: unscaling is a no-op.
        opt.step()
        opt.zero_grad(set_to_none=True)
    return model, opt


@pytest.mark.parametrize("strategy", VALID_STRATEGIES)
def test_healthy_trajectory_bit_exact(strategy):
    _pin()
    stream = _stream(steps=16)
    spikes = {4, 9}
    model, opt, engine = _make_engine(strategy, growth=4)

    for i, (feat, tgt) in enumerate(stream):
        engine.step(feat, tgt, fault="backward" if i in spikes else None)

    ref_model, ref_opt = _reference_run(stream, spikes)
    for got, want in zip(model.parameters(), ref_model.parameters()):
        assert torch.equal(got, want)
    for got, want in zip(opt.exp_avg, ref_opt.exp_avg):
        assert torch.equal(got, want)
    for got, want in zip(opt.exp_avg_sq, ref_opt.exp_avg_sq):
        assert torch.equal(got, want)
    assert opt.step_count == ref_opt.step_count == len(stream) - len(spikes)


# ---------------------------------------------------------------------------
# Gate 1c: after a fixed run of healthy steps the scale doubles back up, and a
# healthy run never trips a false anomaly.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("strategy", VALID_STRATEGIES)
def test_scale_recovers_without_false_alarms(strategy):
    _pin()
    model, opt, engine = _make_engine(strategy, growth=4, scale=2.0 ** 6)
    stream = _stream(steps=12)
    engine.step(*stream[0], fault="backward")  # trigger a drop
    assert math.isclose(engine.scaler.scale, 2.0 ** 5)
    assert engine.scaler.healthy_streak == 0

    scale = engine.scaler.scale
    seen_growth = False
    for feat, tgt in stream[1:]:
        res = engine.step(feat, tgt)
        assert res.applied is True
        assert res.anomaly is None
        if res.scaled_up:
            seen_growth = True
            scale = res.loss_scale
    assert seen_growth
    assert scale > 2.0 ** 5  # grew back above the post-overflow value
    # Exactly the one injected anomaly was recorded; healthy steps never tripped.
    assert len(engine.anomalies) == 1


def test_scale_halves_on_each_overflow_and_grows_after_interval():
    _pin()
    scaler = LossScaler(init_scale=8.0, growth_interval=3)
    scaler.mark_overflow()
    assert scaler.scale == 4.0
    scaler.mark_overflow()
    assert scaler.scale == 2.0
    # Three healthy steps -> one doubling.
    assert scaler.mark_healthy() is False
    assert scaler.mark_healthy() is False
    assert scaler.mark_healthy() is True
    assert scaler.scale == 4.0
    assert scaler.healthy_streak == 0


# ---------------------------------------------------------------------------
# Gate 1d: replaying the legacy bug shows the missed detection the atomic
# engine avoids.
# ---------------------------------------------------------------------------
def test_legacy_replay_misses_detection():
    _pin()
    result = replay_missed_detection()
    # Atomic engine keeps learning through the pulse and crosses the red line.
    assert result.atomic_final >= RISK_RED_LINE
    assert result.atomic_alerts is True
    # Atomic engine applied (almost) every step; the pulse itself was rolled back.
    assert result.atomic_steps_applied == len(result.atomic_trajectory) - 1
    # Legacy wedges at the pulse: it stops applying steps and stays under the line.
    assert result.legacy_steps_applied <= result.pulse_step + 1
    assert result.legacy_final < RISK_RED_LINE
    assert result.legacy_alerts is False
    # The point of the exercise: a real missed detection.
    assert result.missed_detection is True
    # Both trajectories are well formed (no NaN leakage).
    assert all(math.isfinite(v) for v in result.atomic_trajectory)
    assert all(math.isfinite(v) for v in result.legacy_trajectory)


# ---------------------------------------------------------------------------
# The engine also enforces its contract against the stock torch.optim.Adam.
# ---------------------------------------------------------------------------
def test_zero_drift_with_stock_torch_adam():
    _pin()
    stream = _stream()
    torch.manual_seed(3)
    model = AnodeRiskNet()
    opt = as_state_optimizer(torch.optim.Adam(model.parameters(), lr=0.03))
    engine = MixedPrecisionEngine(
        model,
        opt,
        nn.functional.binary_cross_entropy_with_logits,
        LossScaler(init_scale=2.0 ** 8, growth_interval=4),
        strategy="scan",
    )
    engine.step(*stream[0])
    engine.step(*stream[1])
    before = capture_state(opt, list(model.parameters()))
    res = engine.step(*stream[2], fault="backward")
    after = capture_state(opt, list(model.parameters()))
    assert res.applied is False
    assert states_identical(before, after)
    assert engine.scaler.healthy_streak == 0
