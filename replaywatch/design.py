"""Choose the watermark size before touching the plant.

The delay is the ideal one for a known noise level. The detector also protects itself
against process upsets, so it is somewhat slower; `benchmark` shows by how much.
"""

from __future__ import annotations

import numpy as np

from .model import ArxModel


def signal_per_sample(model: ArxModel, hold: int) -> float:
    """E[m^2] / sigma^2 for a unit-amplitude watermark with the given hold."""
    # Average over the position inside a block; block signs are independent.
    total = 0.0
    for phase in range(hold):
        blocks: dict[int, float] = {}
        for j, bj in enumerate(model.b):
            block = (phase - j) // hold
            blocks[block] = blocks.get(block, 0.0) + bj
        total += sum(v * v for v in blocks.values())
    return total / hold / model.sigma**2


def expected_delay(
    model: ArxModel, amplitude: float, hold: int, false_alarm_samples: float
) -> float:
    """Ideal mean number of samples from the start of a replay to the echo alarm."""
    snr = signal_per_sample(model, hold) * amplitude**2
    return float("inf") if snr == 0 else 2 * np.log(false_alarm_samples) / snr


def amplitude_for_delay(
    model: ArxModel, delay_samples: float, hold: int, false_alarm_samples: float
) -> float:
    """Smallest watermark amplitude that reaches the wanted ideal delay."""
    if delay_samples <= 0:
        raise ValueError("delay must be positive")
    snr = signal_per_sample(model, hold)
    return float(np.sqrt(2 * np.log(false_alarm_samples) / (snr * delay_samples)))
