"""Replay of the historical missed-detection bug.

The same cell-voltage glitch series is fed through two trainers:

* the :class:`~electrolysis.engine.MixedPrecisionEngine` (anomaly-atomic), and
* a faithful reconstruction of the *legacy* loop, which on a non-finite
  gradient merely ``continue``-d the optimiser step and forgot to clear the
  residual gradient, halve the loss scale, or guard Adam's moments.

The historical loop zeroes its gradients at the *bottom* of the loop, so an
anomalous step that ``continue``-s skips that cleanup.  The poisoned ``inf``
gradient therefore survives, and every later healthy backward accumulates onto
it, keeping it non-finite forever: the optimiser is wedged at the pulse and the
model freezes.  Meanwhile the atomic engine rolls the pulse back cleanly and
keeps learning, so its risk score climbs past the red line while the legacy
score is stranded below it -- the missed detection that made an erupting cell
look calm.

The replay is fully deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from torch import nn

from .engine import LossScaler, MixedPrecisionEngine
from .models import (
    AnodeRiskNet,
    Standardiser,
    build_voltage_dataset,
    glitch_features,
    risk_probability,
    _generate_windows,
)
from .optim import AdamFP32

# Red-line risk threshold: at/above this the scheduler must emergency-cut.
RISK_RED_LINE = 0.90

_REPLAY_DATA_SEED = 7
_REPLAY_TRAIN_SEED = 11
_REPLAY_BATCH_SEED = 7
_N_FEATURES = 4


@dataclass
class ReplayResult:
    atomic_trajectory: List[float]
    legacy_trajectory: List[float]
    atomic_final: float
    legacy_final: float
    atomic_steps_applied: int
    legacy_steps_applied: int
    pulse_step: int
    atomic_alerts: bool
    legacy_alerts: bool
    missed_detection: bool


def _identity_standardiser() -> Standardiser:
    """Feature batches handed to the replay are already standardised."""

    return Standardiser(mean=torch.zeros(_N_FEATURES), std=torch.ones(_N_FEATURES))


def _make_batches(
    standardiser: Standardiser, *, batch_size: int = 32, n_steps: int = 60
) -> List[tuple]:
    """Deterministic mixed calm/high-risk feature batches, standardised."""

    generator = torch.Generator().manual_seed(_REPLAY_BATCH_SEED)
    batches = []
    half = batch_size // 2
    for _ in range(n_steps):
        calm = _generate_windows(half, high_risk=False, generator=generator)
        high = _generate_windows(half, high_risk=True, generator=generator)
        raw = torch.cat((calm, high), dim=0)
        targets = torch.cat((torch.zeros(half), torch.ones(half)))
        batches.append((standardiser(glitch_features(raw)), targets))
    return batches


def _danger_features(standardiser: Standardiser) -> torch.Tensor:
    generator = torch.Generator().manual_seed(999)
    raw = _generate_windows(4, high_risk=True, generator=generator)
    return standardiser(glitch_features(raw))


def _run_atomic(batches, danger, *, lr, pulse_step, scale_init, growth):
    torch.manual_seed(_REPLAY_TRAIN_SEED)
    torch.use_deterministic_algorithms(True)
    identity = _identity_standardiser()
    model = AnodeRiskNet()
    optimizer = AdamFP32(model.parameters(), lr=lr)
    engine = MixedPrecisionEngine(
        model,
        optimizer,
        nn.functional.binary_cross_entropy_with_logits,
        LossScaler(init_scale=scale_init, growth_interval=growth),
        strategy="scan",
    )
    trajectory = []
    for i, (features, targets) in enumerate(batches):
        engine.step(features, targets, fault="backward" if i == pulse_step else None)
        trajectory.append(risk_probability(model, danger, identity))
    return trajectory, optimizer.step_count


def _run_legacy(batches, danger, *, lr, pulse_step, scale_init):
    """Faithful reconstruction of the buggy historical loop."""

    torch.manual_seed(_REPLAY_TRAIN_SEED)
    torch.use_deterministic_algorithms(True)
    identity = _identity_standardiser()
    model = AnodeRiskNet()
    optimizer = AdamFP32(model.parameters(), lr=lr)
    scale = scale_init
    trajectory = []
    for i, (features, targets) in enumerate(batches):
        inputs = features
        if i == pulse_step:
            inputs = features.clone()
            inputs.reshape(-1)[0] = float("inf")

        # Legacy loop does *not* zero at the top; it zeroes at the bottom after
        # a successful step, and it runs backward unconditionally.  An anomaly
        # ``continue`` therefore leaks the poisoned gradient across steps.
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            logits = model(inputs)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)

        # Backward always runs -- on the pulse this writes inf into .grad.
        (loss * scale).backward()

        poisoned = any(
            p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()
        )
        if poisoned:
            # The historical bug: skip only.  Dirty grads persist across steps.
            trajectory.append(risk_probability(model, danger, identity))
            continue

        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(1.0 / scale)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        trajectory.append(risk_probability(model, danger, identity))
    return trajectory, optimizer.step_count


def replay_missed_detection(
    *,
    lr: float = 0.05,
    pulse_step: int = 2,
    n_steps: int = 60,
    scale_init: float = 2.0 ** 8,
    growth: int = 4,
    red_line: float = RISK_RED_LINE,
) -> ReplayResult:
    """Run both trainers over the same voltage series and report the divergence."""

    _, _, standardiser = build_voltage_dataset(seed=_REPLAY_DATA_SEED)
    batches = _make_batches(standardiser, n_steps=n_steps)
    danger = _danger_features(standardiser)

    atomic_traj, atomic_steps = _run_atomic(
        batches, danger, lr=lr, pulse_step=pulse_step, scale_init=scale_init, growth=growth
    )
    legacy_traj, legacy_steps = _run_legacy(
        batches, danger, lr=lr, pulse_step=pulse_step, scale_init=scale_init
    )

    atomic_final = atomic_traj[-1]
    legacy_final = legacy_traj[-1]
    atomic_alerts = atomic_final >= red_line
    legacy_alerts = legacy_final >= red_line
    return ReplayResult(
        atomic_trajectory=atomic_traj,
        legacy_trajectory=legacy_traj,
        atomic_final=atomic_final,
        legacy_final=legacy_final,
        atomic_steps_applied=atomic_steps,
        legacy_steps_applied=legacy_steps,
        pulse_step=pulse_step,
        atomic_alerts=atomic_alerts,
        legacy_alerts=legacy_alerts,
        missed_detection=atomic_alerts and not legacy_alerts,
    )


__all__ = ["RISK_RED_LINE", "ReplayResult", "replay_missed_detection"]
