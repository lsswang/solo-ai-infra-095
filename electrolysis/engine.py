"""Anomaly-atomic mixed-precision training engine with dynamic loss scaling.

Background
----------
The shop-floor training loop runs bf16 autocast forward/backward against fp32
master weights.  An electromagnetic pulse from the cell line can punch the
back-propagated gradient into ``inf`` / ``NaN``.  The historical loop reacted by
merely *skipping* the optimiser step; it never cleared the poisoned gradient,
never cut the loss scale, and never protected Adam's moments.  The next healthy
batch then accumulated on top of the dirty gradient and dragged the weights off
the true trajectory -- exactly the failure that made an about-to-erupt cell look
calm.

This engine instead treats every iteration as an *atomic* transaction:

1. Forward + scaled backward never mutate master weights or optimiser state.
2. Before the optimiser is ever allowed to touch a weight or a moment, the
   gradient is checked for non-finite values.
3. If anything is non-finite the engine brakes: the dirty gradient is dropped,
   the loss scale is halved, the healthy-streak counter is reset, and the master
   weights, Adam first moment, second moment and step counter are left
   bit-for-bit identical to their pre-iteration values.
4. On a healthy iteration the (bit-exact, power-of-two) unscaled gradient is
   applied.  After ``growth_interval`` consecutive healthy steps the loss scale
   doubles back up.

Two interchangeable verification strategies are provided, with opposite
resource trade-offs:

``"scan"``
    Walk every parameter tensor and run an element-wise finiteness reduction on
    its gradient.  No resident scratch memory; pays a full per-tensor scan on
    every healthy step.

``"shadow"``
    Keep one resident, pre-allocated, parameter-sized scratch ("shadow") buffer;
    copy the gradients into it and run a *single* aggregate L2 norm in double
    precision as a fast breaker.  A non-finite norm exactly implies a non-finite
    gradient element, so this is a lossless finite/non-finite test, but it costs
    a resident buffer that grows linearly with the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import torch
from torch import Tensor, nn

from .optim import AdamFP32, as_state_optimizer

VALID_STRATEGIES = ("scan", "shadow")


@dataclass
class LossScaler:
    """Dynamic loss scale with a consecutive-healthy-step growth schedule."""

    init_scale: float = 2.0 ** 10
    growth_interval: int = 4
    min_scale: float = 1.0
    max_scale: float = 2.0 ** 16

    def __post_init__(self) -> None:
        if self.init_scale <= 0:
            raise ValueError("init_scale must be positive")
        if self.growth_interval < 1:
            raise ValueError("growth_interval must be >= 1")
        self.scale = float(self.init_scale)
        self.healthy_streak = 0

    # -- transitions --------------------------------------------------------
    def mark_healthy(self) -> bool:
        """Record one applied step; return ``True`` when the scale just grew."""

        self.healthy_streak += 1
        if self.healthy_streak >= self.growth_interval:
            self.scale = min(self.scale * 2.0, self.max_scale)
            self.healthy_streak = 0
            return True
        return False

    def mark_overflow(self) -> None:
        """Record an anomalous step: halve the scale and reset the streak."""

        self.scale = max(self.scale * 0.5, self.min_scale)
        self.healthy_streak = 0


@dataclass
class StepResult:
    applied: bool
    anomaly: Optional[str]  # None, "forward_overflow" or "backward_overflow"
    loss_scale: float
    healthy_streak: int
    scaled_up: bool = False


@dataclass
class _StateSnapshot:
    params: List[Tensor]
    exp_avg: List[Tensor]
    exp_avg_sq: List[Tensor]
    step_count: int


def capture_state(optimizer: AdamFP32, params: Sequence[Tensor]) -> _StateSnapshot:
    """Clone every master weight and all optimiser state for drift checks."""

    return _StateSnapshot(
        params=[p.detach().clone() for p in params],
        exp_avg=[m.clone() for m in optimizer.exp_avg],
        exp_avg_sq=[v.clone() for v in optimizer.exp_avg_sq],
        step_count=optimizer.step_count,
    )


def states_identical(a: _StateSnapshot, b: _StateSnapshot) -> bool:
    """Bit-for-bit equality of weights, moments and step counter."""

    if a.step_count != b.step_count:
        return False
    for left, right in zip(a.params, b.params):
        if not torch.equal(left, right):
            return False
    for left, right in zip(a.exp_avg, b.exp_avg):
        if not torch.equal(left, right):
            return False
    for left, right in zip(a.exp_avg_sq, b.exp_avg_sq):
        if not torch.equal(left, right):
            return False
    return True


class MixedPrecisionEngine:
    """Dynamic-loss-scaling trainer with anomaly-atomic rollback."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: AdamFP32,
        loss_fn: Callable[[Tensor, Tensor], Tensor],
        scaler: Optional[LossScaler] = None,
        *,
        strategy: str = "scan",
        device: str = "cpu",
    ) -> None:
        if strategy not in VALID_STRATEGIES:
            raise ValueError(f"strategy must be one of {VALID_STRATEGIES}; got {strategy!r}")
        self.model = model
        # Accept either the explicit-state adapter or a stock torch Adam.
        self.optimizer = as_state_optimizer(optimizer)
        self.loss_fn = loss_fn
        self.scaler = scaler or LossScaler()
        self.strategy = strategy
        self.device = device
        self.params: List[Tensor] = list(model.parameters())

        # Resident, parameter-sized scratch used only by the "shadow" strategy.
        # For the "scan" strategy nothing extra is kept resident.
        self._shadow: Optional[Tensor] = None
        if strategy == "shadow":
            total = sum(p.numel() for p in self.params)
            self._shadow = torch.empty(total, dtype=torch.float32, device=device)

        self.anomalies: List[int] = []  # iteration indices that were rolled back

    # -- strategy-specific finiteness checks --------------------------------
    def _grads_finite_scan(self) -> bool:
        for param in self.params:
            grad = param.grad
            if grad is not None and not torch.isfinite(grad).all():
                return False
        return True

    def _grads_finite_shadow(self) -> bool:
        assert self._shadow is not None
        flat = self._shadow
        offset = 0
        for param in self.params:
            n = param.numel()
            piece = flat[offset : offset + n]
            grad = param.grad
            if grad is None:
                piece.zero_()
            else:
                piece.copy_(grad.reshape(-1))
            offset += n
        # A single double-precision aggregate norm: non-finite iff any element is.
        norm = torch.linalg.vector_norm(flat, dtype=torch.float64)
        return bool(torch.isfinite(norm).item())

    def _grads_finite(self) -> bool:
        if self.strategy == "scan":
            return self._grads_finite_scan()
        return self._grads_finite_shadow()

    # -- one atomic iteration ----------------------------------------------
    def step(
        self,
        features: Tensor,
        targets: Tensor,
        *,
        fault: Optional[str] = None,
    ) -> StepResult:
        """Run one iteration.

        ``fault`` simulates an electromagnetic pulse and is intended for tests
        and the replay harness:

        * ``"forward"`` corrupts an input sample with ``inf`` (a forward spike).
        * ``"backward"`` poisons a gradient element with ``inf`` after backward.

        In both cases the iteration must be rolled back atomically.
        """

        self.optimizer.zero_grad(set_to_none=True)

        inputs = features
        if fault == "forward":
            inputs = features.clone()
            inputs.reshape(-1)[0] = float("inf")

        with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
            logits = self.model(inputs)
            loss = self.loss_fn(logits, targets)

        if not torch.isfinite(loss).all():
            return self._rollback("forward_overflow")

        # Scaled backward; the scale is a power of two so this is lossless.
        (loss * self.scaler.scale).backward()

        if fault == "backward":
            first = self.params[0]
            if first.grad is not None and first.grad.numel() > 0:
                first.grad.reshape(-1)[0] = float("inf")

        if not self._grads_finite():
            return self._rollback("backward_overflow")

        # Unscale.  Division by a power of two is exact, so a healthy scaled
        # step reproduces the scale-free reference update bit for bit.
        inv_scale = 1.0 / self.scaler.scale
        for param in self.params:
            if param.grad is not None:
                param.grad.mul_(inv_scale)

        # Defensive re-check after unscaling (overflow can never be introduced
        # by an exact power-of-two multiply, but this keeps the contract local).
        if not self._grads_finite():
            return self._rollback("backward_overflow")

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        grew = self.scaler.mark_healthy()
        return StepResult(True, None, self.scaler.scale, self.scaler.healthy_streak, grew)

    # -- rollback -----------------------------------------------------------
    def _rollback(self, reason: str) -> StepResult:
        # The optimiser was never stepped, so master weights, both moments and
        # the step counter are already untouched.  Drop the dirty gradient,
        # halve the scale and reset the healthy streak.
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.mark_overflow()
        self.anomalies.append(self.optimizer.step_count)
        return StepResult(False, reason, self.scaler.scale, self.scaler.healthy_streak)

    # -- introspection ------------------------------------------------------
    def resident_extra_bytes(self) -> int:
        """Resident scratch memory attributable to the chosen strategy."""

        return 0 if self._shadow is None else self._shadow.numel() * self._shadow.element_size()


__all__ = [
    "VALID_STRATEGIES",
    "LossScaler",
    "StepResult",
    "MixedPrecisionEngine",
    "capture_state",
    "states_identical",
]
