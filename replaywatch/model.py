"""One-step-ahead ARX model of the loop, identified from a commissioning log.

    y[t] = c + sum a_i y[t-i] + sum b_j u[t-delay-j+1] + e[t]
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ArxModel:
    a: tuple[float, ...]
    b: tuple[float, ...]
    c: float
    delay: int  # samples between a command and its first effect (>= 1)
    sigma: float  # standard deviation of the one-step prediction error

    @property
    def lag(self) -> int:
        """Samples of history needed before the first prediction."""
        return max(len(self.a), self.delay + len(self.b) - 1)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ArxModel:
        return cls(tuple(data["a"]), tuple(data["b"]), data["c"], data["delay"], data["sigma"])

    def residuals(self, u: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Prediction errors for samples lag..T-1 of a log."""
        x, target = _regressors(u, y, len(self.a), len(self.b), self.delay, self.lag)
        return target - x @ np.array([*self.a, *self.b, self.c])

    def input_effect(self, d: np.ndarray) -> np.ndarray:
        """Part of each one-step prediction caused by an input component `d`."""
        out = np.zeros(len(d))
        for j, bj in enumerate(self.b):
            shift = self.delay + j
            out[shift:] += bj * d[: len(d) - shift]
        return out


def _regressors(u, y, na, nb, delay, start):
    t = np.arange(start, len(y))
    cols = [y[t - i] for i in range(1, na + 1)]
    cols += [u[t - delay - j] for j in range(nb)]
    return np.column_stack([*cols, np.ones(len(t))]), y[t]


def fit_arx(
    u: np.ndarray, y: np.ndarray, orders=(2, 4, 6, 8, 10), max_delay: int = 15
) -> ArxModel:
    """Least-squares fit; order and dead time are chosen by BIC on the same rows."""
    u, y = np.asarray(u, float), np.asarray(y, float)
    if u.shape != y.shape or u.ndim != 1:
        raise ValueError("u and y must be 1-D arrays of the same length")
    start = max(orders) + max_delay
    if len(y) < 10 * start:
        raise ValueError(f"commissioning log too short: need at least {10 * start} samples")
    if not (np.isfinite(u).all() and np.isfinite(y).all()):
        raise ValueError("commissioning log contains missing values")
    if np.std(u) < 1e-9:
        raise ValueError("actuator command never moves: the loop cannot be identified")
    best, best_bic = None, np.inf
    for n in orders:
        for delay in range(1, max_delay + 1):
            x, target = _regressors(u, y, n, n, delay, start)
            # Triangularise [regressors | target] once: the last diagonal entry of R
            # is the norm of the residual, so the solve is only needed for the winner.
            r = np.linalg.qr(np.column_stack([x, target]), mode="r")
            rows, params = x.shape
            rss = float(r[-1, -1] ** 2)
            bic = rows * np.log(rss / rows + 1e-300) + params * np.log(rows)
            if bic < best_bic:
                best_bic = bic
                theta = np.linalg.solve(r[:-1, :-1], r[:-1, -1])
                sigma = float(np.sqrt(rss / (rows - params)))
                best = ArxModel(
                    tuple(map(float, theta[:n])),
                    tuple(map(float, theta[n : 2 * n])),
                    float(theta[-1]),
                    delay,
                    sigma,
                )
    return best
