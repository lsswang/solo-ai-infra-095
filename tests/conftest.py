"""Shared pytest configuration: pin torch to a single deterministic CPU thread."""

from __future__ import annotations

import torch


def pytest_configure(config):
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Inter-op pool already initialised in this process.
        pass
    torch.use_deterministic_algorithms(True)
