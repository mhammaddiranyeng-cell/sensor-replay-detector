"""Closed-loop process simulator with sensor attacks. Runs many trials in one pass."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ATTACKS = ("none", "replay", "freeze", "forge", "bias", "covert")


@dataclass(frozen=True)
class Plant:
    """Nonlinear single-loop process: actuator lag, dead time, PI control."""

    name: str
    unit: str
    dt: float  # seconds per sample
    setpoint: float
    u0: float  # command that holds the setpoint, %
    kp: float
    ki: float  # per second
    process_noise: float
    sensor_noise: float
    limit: float  # physical trip level of the real process value
    hold: int  # watermark hold, samples
    amplitude: float  # default watermark amplitude, % of actuator range
    actuator_tau: float = 1.0
    dead_samples: int = 0

    def derivative(self, x, u):
        if self.name == "tank":  # level %, outflow proportional to sqrt(level)
            return 0.02 * u - np.sqrt(np.maximum(x, 0) / 50.0)
        if self.name == "flow":  # m3/h, valve with a nonlinear characteristic
            return (100 * (np.maximum(u, 0) / 100) ** 1.3 - x) / 2.0
        return (20 + 0.8 * u - x) / 40.0  # heater, degC


PLANTS = {
    "flow": Plant("flow", "m3/h", 0.5, 100 * 0.5**1.3, 50, 0.3, 0.15, 0.25, 0.5, 55, 2, 1.5, 0.5),
    "heater": Plant("heater", "degC", 1.0, 60, 50, 1.5, 0.03, 0.03, 0.1, 70, 3, 2.0, 2.0, 8),
    "tank": Plant("tank", "%", 1.0, 50, 50, 2.0, 0.02, 0.03, 0.1, 80, 3, 2.0, 2.0),
}


@dataclass
class Run:
    """Arrays of shape (samples, trials)."""

    y: np.ndarray  # what the controller and the detector receive
    u: np.ndarray  # command sent, watermark included
    watermark: np.ndarray  # watermark actually sent, after actuator limits
    actual: np.ndarray  # true process value, hidden during an attack


class _Process:
    def __init__(self, plant: Plant, trials: int, rng: np.random.Generator):
        self.p, self.rng = plant, rng
        self.x = np.full(trials, float(plant.setpoint))
        self.actuator = np.full(trials, float(plant.u0))
        self.pipe = [self.actuator.copy() for _ in range(plant.dead_samples)]

    def measure(self):
        return self.x + self.p.sensor_noise * self.rng.standard_normal(self.x.shape)

    def step(self, u, load=0.0):
        p = self.p
        self.actuator = self.actuator + (u - self.actuator) * (1 - np.exp(-p.dt / p.actuator_tau))
        self.pipe.append(self.actuator)
        drive = self.pipe.pop(0)
        noise = p.process_noise * self.rng.standard_normal(self.x.shape)
        self.x = self.x + p.dt * p.derivative(self.x, drive + load) + noise


class _PI:
    def __init__(self, plant: Plant, trials: int):
        self.p = plant
        self.integral = np.full(trials, float(plant.u0))

    def __call__(self, y):
        error = self.p.setpoint - y
        self.integral = np.clip(self.integral + self.p.ki * self.p.dt * error, 0, 100)
        return np.clip(self.integral + self.p.kp * error, 0, 100)


def simulate(
    plant: Plant,
    watermark: np.ndarray,
    attack: str = "none",
    start: int = 0,
    push: float = 15.0,
    bias: float = 3.0,
    load: float = 0.0,
    seed: int = 0,
) -> Run:
    """Run the loop for `watermark.shape` = (samples, trials).

    From sample `start` the attacker adds `push` % to the real actuator and hides it:

    replay  loops the sensor recording made just before the attack
    freeze  repeats the last value
    forge   sends the output of its own accurate simulator of the healthy loop
    bias    adds `bias` process units to the real measurement (actuator untouched)
    covert  as forge, but the simulator is fed the live command, watermark included

    `load` is a legitimate process disturbance, in % of actuator, from `start` on.
    """
    if attack not in ATTACKS:
        raise ValueError(f"unknown attack {attack!r}; choose from {', '.join(ATTACKS)}")
    samples, trials = watermark.shape
    if attack in ("replay", "freeze") and start < 1:
        raise ValueError("this attack needs some recorded samples before `start`")
    seeds = np.random.SeedSequence(seed).spawn(2)
    real = _Process(plant, trials, np.random.default_rng(seeds[0]))
    twin = _Process(plant, trials, np.random.default_rng(seeds[1]))
    pi, twin_pi = _PI(plant, trials), _PI(plant, trials)
    y, u, wm, actual = (np.empty((samples, trials)) for _ in range(4))
    recorded = min(start, 900)
    for t in range(samples):
        active = attack != "none" and t >= start
        actual[t] = real.x
        seen = real.measure()
        fake = twin.measure() if attack in ("forge", "covert") else None
        if active:
            if attack == "replay":
                seen = y[start - recorded + (t - start) % recorded]
            elif attack == "freeze":
                seen = y[start - 1]
            elif attack == "bias":
                seen = seen + bias
            else:
                seen = fake
        y[t] = seen
        base = pi(seen)
        u[t] = np.clip(base + watermark[t], 0, 100)
        wm[t] = u[t] - base
        if attack == "forge":
            twin.step(twin_pi(fake))
        elif attack == "covert":
            twin.step(u[t])
        hidden_push = push if active and attack != "bias" else 0.0
        real.step(np.clip(u[t] + hidden_push, 0, 100), load if t >= start else 0.0)
    return Run(y, u, wm, actual)
