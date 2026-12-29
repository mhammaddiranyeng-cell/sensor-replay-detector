"""Keyed pseudo-random watermark added to the actuator command.

Each block of `hold` samples gets a sign taken from HMAC-SHA256(key, loop id, block
number). Whoever holds the key can regenerate the sequence for any sample counter;
without the key the next sign is a coin toss, even after watching all earlier ones.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Watermark:
    key: bytes = field(repr=False)
    amplitude: float
    hold: int = 5
    loop_id: str = "loop-1"

    def __post_init__(self) -> None:
        if len(self.key) < 16:
            raise ValueError("watermark key must be at least 16 bytes")
        if self.hold < 1:
            raise ValueError("hold must be >= 1")
        if self.amplitude < 0:
            raise ValueError("amplitude must be >= 0")

    def _sign(self, block: int) -> int:
        message = f"{self.loop_id}|{block}".encode()
        return 1 if hmac.new(self.key, message, hashlib.sha256).digest()[0] & 1 else -1

    def value(self, k: int) -> float:
        """Watermark for sample counter `k`. The counter must never restart."""
        return self.amplitude * self._sign(k // self.hold)

    def sequence(self, start: int, length: int) -> np.ndarray:
        first, last = start // self.hold, (start + length - 1) // self.hold
        signs = np.array([self._sign(b) for b in range(first, last + 1)], dtype=float)
        return self.amplitude * signs[np.arange(start, start + length) // self.hold - first]


def presence(u: np.ndarray, watermark: np.ndarray) -> float:
    """How much of `watermark` the logged command `u` contains: about 1 yes, 0 no.

    With the wrong key, counter or hold the echo test has nothing to find and would
    stay quiet forever, so check this before trusting an OK.
    """
    du, dw = np.diff(np.asarray(u, float)), np.diff(np.asarray(watermark, float))
    use = np.isfinite(du) & (dw != 0)
    if use.sum() < 20:
        return float("nan")
    return float(np.sum(du[use] * dw[use]) / np.sum(dw[use] ** 2))
