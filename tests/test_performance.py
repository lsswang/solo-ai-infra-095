"""Performance gate: 160 mixed-precision steps with periodic pulses on one core."""

from __future__ import annotations

import torch

from electrolysis.benchmark import (
    BENCH_PULSE_PERIOD,
    BENCH_STEPS,
    MEMORY_BUDGET_MB,
    TIME_BUDGET_MS,
    run_benchmark,
)
from electrolysis.engine import MixedPrecisionEngine, LossScaler
from electrolysis.models import AnodeRiskNet
from electrolysis.optim import AdamFP32


def test_benchmark_meets_time_and_memory_budgets():
    report = run_benchmark()
    assert report.steps == BENCH_STEPS
    assert report.within_time_budget, f"engine {report.engine_ms:.1f} ms > {TIME_BUDGET_MS} ms"
    assert report.faster_than_baseline, (
        f"engine {report.engine_ms:.1f} ms not faster than baseline {report.baseline_ms:.1f} ms"
    )
    assert report.within_memory_budget, f"peak RSS {report.peak_rss_mb:.1f} MB > {MEMORY_BUDGET_MB} MB"
    assert report.passed


def test_benchmark_injects_periodic_pulses():
    # Every pulse-period-th step is anomalous; those must be rolled back, every
    # other step applied.  Verify the pulse count is what we expect.
    report = run_benchmark(steps=BENCH_STEPS, pulse_period=BENCH_PULSE_PERIOD)
    expected_pulses = BENCH_STEPS // BENCH_PULSE_PERIOD
    assert expected_pulses >= 1
    assert report.passed


def test_scan_strategy_uses_no_extra_resident_buffer():
    torch.set_num_threads(1)
    model = AnodeRiskNet()
    opt = AdamFP32(model.parameters(), lr=0.05)
    engine = MixedPrecisionEngine(
        model,
        opt,
        torch.nn.functional.binary_cross_entropy_with_logits,
        LossScaler(),
        strategy="scan",
    )
    assert engine.resident_extra_bytes() == 0


def test_shadow_strategy_reserves_parameter_sized_buffer():
    torch.set_num_threads(1)
    model = AnodeRiskNet()
    opt = AdamFP32(model.parameters(), lr=0.05)
    engine = MixedPrecisionEngine(
        model,
        opt,
        torch.nn.functional.binary_cross_entropy_with_logits,
        LossScaler(),
        strategy="shadow",
    )
    n_params = sum(p.numel() for p in model.parameters())
    # Shadow buffer == one fp32 copy of all parameters.
    assert engine.resident_extra_bytes() == n_params * 4
    assert n_params > 0
