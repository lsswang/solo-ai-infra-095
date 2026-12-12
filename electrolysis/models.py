"""Voltage-glitch analytics and the anode-effect risk classifier.

A pre-baked aluminium electrolysis cell emits a high-frequency cell-voltage
trace.  An approaching *anode effect* shows up as electromagnetic glitches:
short bursts of large excursions that push the window's dispersion and the
count of extreme samples far above a calm baseline.

This module turns raw voltage windows into a small summary feature vector and
wraps a tiny MLP that maps that vector to the logit of the anode-effect risk.
Everything is deterministic and CPU-only so the training engine can be
replayed bit-for-bit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch import Tensor, nn

# Feature layout produced by :func:`glitch_features`.
FEATURE_NAMES: Tuple[str, ...] = ("v_mean", "v_std", "spike_rate", "max_dev")

# A sample is a "spike" when it deviates from the window mean by more than
# this many volts.  Nominal cell voltage is ~4.2 V; a healthy trace stays
# within a handful of millivolts, electromagnetic pulses do not.
SPIKE_THRESHOLD_V = 0.15

# Nominal cell voltage used by the synthetic window generator.
NOMINAL_CELL_VOLTAGE = 4.2


class AnodeRiskNet(nn.Module):
    """Tiny MLP mapping window summary features to an anode-effect logit.

    Kept deliberately small: the shop-floor industrial PC that runs this model
    has to share a single core with the rest of the control loop.
    """

    def __init__(self, n_features: int = len(FEATURE_NAMES), hidden: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(n_features, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, features: Tensor) -> Tensor:  # (N, F) -> (N,)
        hidden = torch.relu(self.fc1(features))
        return self.fc2(hidden).squeeze(-1)


def glitch_features(windows: Tensor) -> Tensor:
    """Summarise raw voltage windows into the four risk features.

    Parameters
    ----------
    windows:
        ``(N, W)`` tensor of cell-voltage samples (volts).

    Returns
    -------
    ``(N, 4)`` tensor of ``(mean, std, spike_rate, max_abs_dev)``.
    """

    if windows.dim() != 2:
        raise ValueError(f"windows must be 2-D (N, W); got {tuple(windows.shape)}")
    mean = windows.mean(dim=1)
    centred = windows - mean.unsqueeze(1)
    std = centred.pow(2).mean(dim=1).sqrt()
    deviation = centred.abs()
    max_dev = deviation.max(dim=1).values
    spike_rate = (deviation > SPIKE_THRESHOLD_V).to(windows.dtype).mean(dim=1)
    return torch.stack((mean, std, spike_rate, max_dev), dim=1)


def _generate_windows(
    n: int, *, high_risk: bool, generator: torch.Generator, window_len: int = 32
) -> Tensor:
    """Generate a block of raw cell-voltage windows.

    Calm windows wobble by a few millivolts around the nominal voltage.  A
    cell drifting toward an anode effect carries electromagnetic glitches: a
    minority of samples jump by hundreds of millivolts, which inflates the
    standard deviation, the spike rate and the maximum excursion.
    """

    if high_risk:
        base_noise = 0.05
        windows = NOMINAL_CELL_VOLTAGE + base_noise * torch.randn(
            (n, window_len), generator=generator
        )
        # ~35-65 % of samples carry a glitch, amplitude 0.2-0.6 V.
        mask = torch.rand((n, window_len), generator=generator) < 0.5
        magnitude = 0.2 + 0.4 * torch.rand((n, window_len), generator=generator)
        sign = torch.where(
            torch.rand((n, window_len), generator=generator) < 0.5,
            torch.full((n, window_len), -1.0),
            torch.full((n, window_len), 1.0),
        )
        windows = windows + mask.to(windows.dtype) * sign * magnitude
    else:
        windows = NOMINAL_CELL_VOLTAGE + 0.02 * torch.randn(
            (n, window_len), generator=generator
        )
    return windows


@dataclass(frozen=True)
class Standardiser:
    """Fixed affine feature normaliser so replay runs stay reproducible."""

    mean: Tensor
    std: Tensor

    def __call__(self, features: Tensor) -> Tensor:
        return (features - self.mean) / self.std


def build_voltage_dataset(
    seed: int = 7,
    *,
    n_calm: int = 64,
    n_high: int = 64,
    window_len: int = 32,
    standardiser: Standardiser | None = None,
) -> Tuple[Tensor, Tensor, Standardiser]:
    """Build a standardised, labelled voltage-window dataset.

    Returns ``(features, targets, standardiser)`` where ``features`` is
    ``(n_calm + n_high, 4)`` and ``targets`` is ``0`` for calm and ``1`` for
    high-risk windows.
    """

    generator = torch.Generator().manual_seed(seed)
    calm = _generate_windows(n_calm, high_risk=False, generator=generator, window_len=window_len)
    high = _generate_windows(n_high, high_risk=True, generator=generator, window_len=window_len)
    raw = torch.cat((calm, high), dim=0)
    targets = torch.cat((torch.zeros(n_calm), torch.ones(n_high)))
    features = glitch_features(raw)
    if standardiser is None:
        standardiser = Standardiser(
            mean=features.mean(dim=0),
            std=features.std(dim=0, unbiased=False).clamp_min(1e-6),
        )
    return standardiser(features), targets, standardiser


def risk_probability(model: AnodeRiskNet, features: Tensor, standardiser: Standardiser) -> float:
    """Evaluate the anode-effect risk probability for a single window set."""

    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits = model(standardiser(features))
    return torch.sigmoid(logits.float()).mean().item()


__all__ = [
    "FEATURE_NAMES",
    "SPIKE_THRESHOLD_V",
    "NOMINAL_CELL_VOLTAGE",
    "AnodeRiskNet",
    "Standardiser",
    "glitch_features",
    "build_voltage_dataset",
    "risk_probability",
]
