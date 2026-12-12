"""A small, fully-explicit Adam optimiser.

The training engine needs to reason about *every* piece of mutable optimiser
state -- the first moment, the second moment and the step counter -- so that an
anomalous iteration can be guaranteed to leave all of it bit-for-bit untouched.
``torch.optim.Adam`` hides that state behind a lazily-created ``state_dict``;
this implementation keeps it in plain, addressable tensors instead.

The update is the textbook Adam step, evaluated with in-place tensor ops so the
result is bit-reproducible on a single CPU thread.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence

import torch
from torch import Tensor


class AdamFP32:
    """Vanilla Adam over a sequence of fp32 parameter tensors."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-2,
        betas: Sequence[float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        self.params: List[Tensor] = [p for p in params if p.requires_grad]
        self.lr = float(lr)
        self.beta1, self.beta2 = (float(b) for b in betas)
        self.eps = float(eps)

        # Explicit optimiser state.  ``step`` mirrors PyTorch and counts the
        # number of *applied* updates (anomalous iterations must not advance it).
        self.exp_avg: List[Tensor] = [torch.zeros_like(p) for p in self.params]
        self.exp_avg_sq: List[Tensor] = [torch.zeros_like(p) for p in self.params]
        self.step_count: int = 0

    # -- gradient lifecycle -------------------------------------------------
    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    # -- update -------------------------------------------------------------
    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        b1, b2 = self.beta1, self.beta2
        bias_correction1 = 1.0 - b1 ** self.step_count
        bias_correction2 = 1.0 - b2 ** self.step_count
        for param, exp_avg, exp_avg_sq in zip(self.params, self.exp_avg, self.exp_avg_sq):
            grad = param.grad
            if grad is None:
                continue
            # First and second moment estimates.
            exp_avg.mul_(b1).add_(grad, alpha=1.0 - b1)
            exp_avg_sq.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            # Bias-corrected update.
            denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(self.eps)
            param.addcdiv_(exp_avg, denom, value=-(self.lr / bias_correction1))

    # -- introspection ------------------------------------------------------
    def state_tensors(self) -> tuple:
        """Return references to ``(params, exp_avg, exp_avg_sq, step_count)``."""

        return (self.params, self.exp_avg, self.exp_avg_sq, self.step_count)


def as_state_optimizer(optimizer) -> AdamFP32:
    """Return an :class:`AdamFP32` view over a stock ``torch.optim.Adam``.

    A stock Adam keeps its moments lazily inside ``optimizer.state``; this
    adapter exposes those very tensors (no copies) through the explicit
    ``exp_avg`` / ``exp_avg_sq`` / ``step_count`` attributes and forwards
    :meth:`step` / :meth:`zero_grad` to the underlying optimiser.  The
    mixed-precision engine then gets the same anomaly-atomic guarantees
    against the canonical PyTorch state.

    Stock Adam materialises its state lazily on the first step.  To guarantee
    the state exists (and to make an anomalous *first* iteration leave a
    well-defined zero state) we run one no-op step on zero gradients before
    returning, restoring the parameter values afterwards.
    """

    if isinstance(optimizer, AdamFP32):
        return optimizer

    params = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]

    # Force materialisation of per-parameter state with a zero-gradient step,
    # then restore parameters so the returned optimiser is observationally
    # equivalent to a fresh one.
    backup = [p.detach().clone() for p in params]
    for p in params:
        p.grad = torch.zeros_like(p)
    optimizer.step()
    for p, saved in zip(params, backup):
        p.data.copy_(saved)
        p.grad = None

    exp_avg = [optimizer.state[p]["exp_avg"] for p in params]
    exp_avg_sq = [optimizer.state[p]["exp_avg_sq"] for p in params]

    adapter = AdamFP32(params, lr=optimizer.param_groups[0]["lr"])
    # Discard the adapter's own zero tensors; bind to the stock state instead.
    adapter.params = params
    adapter.exp_avg = exp_avg
    adapter.exp_avg_sq = exp_avg_sq
    adapter._underlying = optimizer  # type: ignore[attr-defined]

    # Mirror the stock optimiser's step counter (it was advanced once above).
    step_tensor = optimizer.state[params[0]]["step"]
    adapter.step_count = int(step_tensor.item())

    # Route step/zero_grad to the underlying implementation.
    def _zero_grad(set_to_none: bool = True) -> None:
        optimizer.zero_grad(set_to_none=set_to_none)

    def _step() -> None:
        optimizer.step()
        adapter.step_count = int(optimizer.state[params[0]]["step"].item())

    adapter.zero_grad = _zero_grad  # type: ignore[assignment]
    adapter.step = _step  # type: ignore[assignment]
    return adapter


__all__ = ["AdamFP32", "as_state_optimizer"]

