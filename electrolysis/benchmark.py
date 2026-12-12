"""Single-core performance harness for the anomaly-atomic engine.

Runs 160 mixed-precision training steps with a periodic electromagnetic pulse
injected, and compares against a *conservative baseline* that takes a full
serialisation backup of every weight and all optimiser state on every step
(the brute-force way to guarantee safety, before the atomic design).

Reports:

* total engine time (must stay under :data:`TIME_BUDGET_MS`),
* the conservative-baseline time (engine must be faster),
* peak resident set size of the process (must stay under
  :data:`MEMORY_BUDGET_MB`).

The harness pins torch to a single thread so the numbers are meaningful on the
shop-floor industrial PC.
"""

from __future__ import annotations

import io
import resource
import time
from dataclasses import dataclass, asdict
from typing import Dict

import torch
from torch import nn

from .engine import LossScaler, MixedPrecisionEngine
from .models import AnodeRiskNet, build_voltage_dataset
from .optim import AdamFP32

TIME_BUDGET_MS = 500.0
MEMORY_BUDGET_MB = 500.0

# 160 steps, a pulse every 20 steps.
BENCH_STEPS = 160
BENCH_PULSE_PERIOD = 20


@dataclass
class BenchmarkReport:
    steps: int
    strategy: str
    engine_ms: float
    baseline_ms: float
    speedup: float
    peak_rss_mb: float
    time_budget_ms: float
    memory_budget_mb: float
    within_time_budget: bool
    faster_than_baseline: bool
    within_memory_budget: bool

    @property
    def passed(self) -> bool:
        return (
            self.within_time_budget
            and self.faster_than_baseline
            and self.within_memory_budget
        )

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


def _pin_single_thread() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Already initialised in this process -- harmless.
        pass


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux: KiB -> MiB


def _make_training_stream(steps: int, batch_size: int = 32):
    """Deterministic stream of (features, targets) and a pulse mask."""

    features, targets, _ = build_voltage_dataset(seed=7, n_calm=64, n_high=64)
    generator = torch.Generator().manual_seed(1234)
    stream = []
    n = features.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, n, (batch_size,), generator=generator)
        stream.append((features[idx], targets[idx]))
    pulses = [i % BENCH_PULSE_PERIOD == BENCH_PULSE_PERIOD - 1 for i in range(steps)]
    return stream, pulses


def _serialise_full_state(model: nn.Module, optimizer: AdamFP32) -> bytes:
    """The conservative baseline: back up weights + every optimiser tensor."""

    buffer = io.BytesIO()
    payload = {
        "params": [p.detach().cpu() for p in model.parameters()],
        "exp_avg": [m.detach().cpu() for m in optimizer.exp_avg],
        "exp_avg_sq": [v.detach().cpu() for v in optimizer.exp_avg_sq],
        "step_count": optimizer.step_count,
    }
    torch.save(payload, buffer)
    return buffer.getvalue()


def run_benchmark(
    *,
    steps: int = BENCH_STEPS,
    pulse_period: int = BENCH_PULSE_PERIOD,
    strategy: str = "scan",
) -> BenchmarkReport:
    """Benchmark the engine against the per-step full-serialisation baseline."""

    _pin_single_thread()
    stream, _ = _make_training_stream(steps)
    # Recompute the pulse mask to honour a caller-supplied period.
    pulses = [i % pulse_period == pulse_period - 1 for i in range(steps)]

    loss_fn = nn.functional.binary_cross_entropy_with_logits

    # -- engine pass --------------------------------------------------------
    torch.manual_seed(2024)
    model = AnodeRiskNet()
    optimizer = AdamFP32(model.parameters(), lr=0.05)
    engine = MixedPrecisionEngine(
        model, optimizer, loss_fn, LossScaler(init_scale=2.0 ** 10, growth_interval=4), strategy=strategy
    )

    # Warm up autocast/allocator so the timed loop measures steady state.
    warm_feat, warm_tgt = stream[0]
    engine.step(warm_feat, warm_tgt)
    engine.scaler.scale = 2.0 ** 10
    engine.scaler.healthy_streak = 0

    t0 = time.perf_counter()
    for i, (features, targets) in enumerate(stream):
        fault = "backward" if pulses[i] else None
        engine.step(features, targets, fault=fault)
    engine_ms = (time.perf_counter() - t0) * 1000.0

    # -- conservative baseline pass ----------------------------------------
    torch.manual_seed(2024)
    base_model = AnodeRiskNet()
    base_opt = AdamFP32(base_model.parameters(), lr=0.05)
    base_engine = MixedPrecisionEngine(
        base_model,
        base_opt,
        loss_fn,
        LossScaler(init_scale=2.0 ** 10, growth_interval=4),
        strategy="scan",
    )
    base_engine.step(warm_feat, warm_tgt)
    base_engine.scaler.scale = 2.0 ** 10
    base_engine.scaler.healthy_streak = 0

    t0 = time.perf_counter()
    for i, (features, targets) in enumerate(stream):
        fault = "backward" if pulses[i] else None
        base_engine.step(features, targets, fault=fault)
        _serialise_full_state(base_model, base_opt)  # full backup every step
    baseline_ms = (time.perf_counter() - t0) * 1000.0

    peak_rss = _peak_rss_mb()
    return BenchmarkReport(
        steps=steps,
        strategy=strategy,
        engine_ms=engine_ms,
        baseline_ms=baseline_ms,
        speedup=baseline_ms / engine_ms if engine_ms > 0 else float("inf"),
        peak_rss_mb=peak_rss,
        time_budget_ms=TIME_BUDGET_MS,
        memory_budget_mb=MEMORY_BUDGET_MB,
        within_time_budget=engine_ms <= TIME_BUDGET_MS,
        faster_than_baseline=engine_ms < baseline_ms,
        within_memory_budget=peak_rss <= MEMORY_BUDGET_MB,
    )


__all__ = [
    "TIME_BUDGET_MS",
    "MEMORY_BUDGET_MB",
    "BENCH_STEPS",
    "BENCH_PULSE_PERIOD",
    "BenchmarkReport",
    "run_benchmark",
]
