"""Two sequential tests that run side by side on every sample.

Echo test   Is the response to our secret watermark present in the sensor signal?
            r[t] is the prediction error and m[t] the part of the prediction caused by
            the watermark. Live sensor: r ~ N(0, s2). Sensor that never saw the
            watermark: r ~ N(-m, s2). CUSUM on that log-likelihood ratio.
Model test  Does the sensor still obey the process model? CUSUMs for a shift in the
            mean (up / down) and for a rise in the variance of r.

For a CUSUM of a log-likelihood ratio, a threshold of ln(N) gives a mean time between
false alarms of at least N samples (Lorden, 1971), if the residuals are white Gaussian.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .model import ArxModel


class Verdict(str, Enum):
    OK = "OK"
    PROCESS_CHANGE = "PROCESS_CHANGE"  # model broken, but the sensor is live
    SENSOR_NOT_LIVE = "SENSOR_NOT_LIVE"  # the watermark echo is missing


@dataclass(frozen=True)
class DetectorConfig:
    false_alarm_samples: float = 1e6  # target mean samples between false alarms, per test
    shift: float = 0.5  # mean shift, in sigmas, the model test is tuned for
    variance_ratio: float = 2.0  # variance rise the model test is tuned for
    adapt_window: float = 100.0  # samples; tracks residual offset and spread
    gain_window: float = 300.0  # samples; smoothing of the displayed echo gain


class Detector:
    """Feed one sample at a time. Accepts scalars, or arrays to run many loops at once."""

    def __init__(self, model: ArxModel, hold: int, config: DetectorConfig | None = None):
        self.model = model
        self.hold = hold  # must match the watermark
        self.config = config or DetectorConfig()
        self.h_echo = float(np.log(self.config.false_alarm_samples))
        self.h_model = float(np.log(3 * self.config.false_alarm_samples))  # three CUSUMs
        lag = model.lag
        self._y: deque = deque(maxlen=lag)
        self._u: deque = deque(maxlen=lag)
        self._d: deque = deque(maxlen=lag)
        self.reset()

    def reset(self) -> None:
        """Clear history and alarms, e.g. after the operator acknowledged one."""
        self.skip_gap()
        self.echo_score = 0.0
        self._up = self._down = self._var = 0.0
        self._mean = 0.0
        self._power = self._fast_power = self.model.sigma**2
        self._num = self._den = 0.0

    def skip_gap(self) -> None:
        """Call after missing samples: scores are kept, sample history is dropped."""
        for buffer in (self._y, self._u, self._d):
            buffer.clear()

    @property
    def model_score(self):
        return np.maximum(np.maximum(self._up, self._down), self._var)

    @property
    def echo_gain(self):
        """Share of the expected watermark response seen in the sensor: 1 live, 0 not."""
        den = np.asarray(self._den, float)
        return np.where(den > 0, 1 + self._num / np.where(den > 0, den, 1), np.nan)[()]

    def update(self, y, u, watermark) -> None:
        """`y` is the measurement; `u` and `watermark` are the command sent right after it.

        `u` already includes `watermark`.
        """
        if len(self._y) == self.model.lag:
            self._score(y)
        self._y.append(y)
        self._u.append(u)
        self._d.append(watermark)

    def _score(self, y) -> None:
        m, cfg = self.model, self.config
        predicted = m.c
        for i, ai in enumerate(m.a, start=1):
            predicted = predicted + ai * self._y[-i]
        effect = 0.0
        for j, bj in enumerate(m.b):
            predicted = predicted + bj * self._u[-m.delay - j]
            effect = effect + bj * self._d[-m.delay - j]
        r = y - predicted

        # Model test, against the commissioning residual spread.
        z = r / m.sigma
        k, rho = cfg.shift, cfg.variance_ratio
        self._up = np.maximum(0.0, self._up + k * z - k * k / 2)
        self._down = np.maximum(0.0, self._down - k * z - k * k / 2)
        self._var = np.maximum(
            0.0, self._var + 0.5 * (z * z * (1 - 1 / rho) - np.log(rho))
        )

        # Echo test. A real upset shifts r for a while. Over one watermark block that
        # shift looks like evidence for or against an echo purely by luck, so the
        # evidence is scaled down while the spread is larger than a replay can explain.
        base = m.sigma**2
        centred = r - self._mean
        square = centred * centred
        self._fast_power = self._fast_power + (square - self._fast_power) / (2 * self.hold + 1)
        upset = np.maximum(self._fast_power - 3 * base, 0.0)
        s2 = np.maximum(base, self._power) + self.hold * upset
        self.echo_score = np.maximum(
            0.0, self.echo_score - (2 * centred * effect + effect * effect) / (2 * s2)
        )
        w, g = 1 / cfg.adapt_window, 1 / cfg.gain_window
        self._mean = self._mean + w * centred
        self._power = self._power + w * (square - self._power)
        self._num = (1 - g) * self._num + g * centred * effect
        self._den = (1 - g) * self._den + g * effect * effect

    @property
    def echo_alarm(self):
        return self.echo_score > self.h_echo

    @property
    def model_alarm(self):
        return self.model_score > self.h_model

    @property
    def verdict(self) -> Verdict:
        """Current verdict (single loop only)."""
        if self.echo_alarm:
            return Verdict.SENSOR_NOT_LIVE
        return Verdict.PROCESS_CHANGE if self.model_alarm else Verdict.OK
