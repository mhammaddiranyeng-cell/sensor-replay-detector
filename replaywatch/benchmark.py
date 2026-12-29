"""Monte-Carlo benchmark: every attack, with and without the watermark."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from .design import expected_delay
from .detector import Detector, DetectorConfig
from .model import ArxModel, fit_arx
from .simulate import PLANTS, Plant, simulate
from .watermark import Watermark

DEMO_KEY = b"demo-key-do-not-use-on-a-plant"
START = 1000  # attack start, samples
WINDOW = 1000  # samples after the start in which an alarm counts

# label, attack, load disturbance (% of actuator)
SCENARIOS = [
    ("Normal operation", "none", 0.0),
    ("Load upset -5 %", "none", -5.0),
    ("Load upset +20 %", "none", 20.0),
    ("Sensor bias", "bias", 0.0),
    ("Replay", "replay", 0.0),
    ("Frozen value", "freeze", 0.0),
    ("Forged by simulator", "forge", 0.0),
    ("Covert (reads commands)", "covert", 0.0),
]


def watermarks(plant: Plant, amplitude: float, samples: int, trials: int, tag: str) -> np.ndarray:
    return np.column_stack(
        [
            Watermark(DEMO_KEY, amplitude, plant.hold, f"{tag}-{i}").sequence(0, samples)
            for i in range(trials)
        ]
    )


def commission(plant: Plant, samples: int = 4000, seed: int = 1) -> ArxModel:
    """Identify the model from a run with a watermark three times the normal size."""
    run = simulate(plant, watermarks(plant, 3 * plant.amplitude, samples, 1, "fit"), seed=seed)
    return fit_arx(run.u[:, 0], run.y[:, 0])


def first_alarms(detector: Detector, run) -> tuple[np.ndarray, np.ndarray]:
    """First sample of the echo and model alarm per trial, -1 if there is none."""
    samples, trials = run.y.shape
    echo, model = np.full(trials, -1), np.full(trials, -1)
    for t in range(samples):
        detector.update(run.y[t], run.u[t], run.watermark[t])
        echo[(echo < 0) & detector.echo_alarm] = t
        model[(model < 0) & detector.model_alarm] = t
    return echo, model


@dataclass
class Row:
    label: str
    model_off: tuple[float, float]  # model test, no watermark: (share alarmed, median delay)
    model_on: tuple[float, float]
    echo_on: tuple[float, float]
    trip: float  # median delay until the real process passes its trip level


@dataclass
class PlantResult:
    plant: Plant
    model: ArxModel
    ideal_delay: float
    deviation_off: float
    deviation_on: float
    early: int  # alarms before the attack start, over all watermarked trials
    rows: list[Row]


def _summary(alarms: np.ndarray, start: int) -> tuple[float, float]:
    hits = alarms[alarms >= start] - start
    return len(hits) / len(alarms), float(np.median(hits)) if len(hits) else np.nan


def run_plant(name: str, trials: int = 100, seed: int = 10) -> PlantResult:
    plant = PLANTS[name]
    model = commission(plant)
    config = DetectorConfig()
    samples = START + WINDOW
    rows, deviation, early = [], {}, 0
    for n, (label, attack, load) in enumerate(SCENARIOS):
        stats = {}
        for amplitude in (0.0, plant.amplitude):
            marks = watermarks(plant, amplitude, samples, trials, f"run-{n}")
            run = simulate(plant, marks, attack, START, load=load, seed=seed + n)
            echo, alarm = first_alarms(Detector(model, plant.hold, config), run)
            stats[amplitude > 0] = _summary(echo, START), _summary(alarm, START)
            if attack == "none" and load == 0:
                deviation[amplitude > 0] = float(run.actual[200:].std())
            if amplitude:
                early += int(np.sum((echo >= 0) & (echo < START)))
                early += int(np.sum((alarm >= 0) & (alarm < START)))
                over = run.actual[START:] > plant.limit
                crossed = over.any(axis=0)
                late = np.where(crossed, over.argmax(axis=0), np.inf)
                trip = float(np.median(late))
        rows.append(Row(label, stats[False][1], stats[True][1], stats[True][0], trip))
    ideal = expected_delay(model, plant.amplitude, plant.hold, config.false_alarm_samples)
    return PlantResult(plant, model, ideal, deviation[False], deviation[True], early, rows)


def run_all(plants: list[str], trials: int, jobs: int = 1) -> list[PlantResult]:
    if jobs > 1 and len(plants) > 1:
        with ProcessPoolExecutor(jobs) as pool:
            return list(pool.map(run_plant, plants, [trials] * len(plants)))
    return [run_plant(name, trials) for name in plants]


def to_markdown(results: list[PlantResult], trials: int) -> str:
    out = ["# Benchmark", ""]
    out.append(
        f"{trials} simulated trials per cell. A cell shows the share of trials that raised the "
        f"alarm within {WINDOW} samples and the median delay in seconds. *Trip* is the median "
        "time until the real process value passes its trip level."
    )
    for r in results:
        p = r.plant

        def cell(stat, dt=p.dt):
            share, delay = stat
            return "–" if share == 0 else f"{share:.0%} / {delay * dt:.0f} s"

        out += [
            "",
            f"## {p.name}",
            "",
            f"Watermark ±{p.amplitude:g} % of actuator range, new sign every "
            f"{p.hold * p.dt:g} s. Standard deviation of the real process value: "
            f"{r.deviation_off:.2f} {p.unit} without it, {r.deviation_on:.2f} {p.unit} with it. "
            f"Ideal echo delay {r.ideal_delay * p.dt:.0f} s. "
            f"Alarms before the event, all trials: {r.early}.",
            "",
            "| Scenario | Model test, no watermark | Model test, watermark "
            "| Echo test (sensor not live) | Trip |",
            "|---|---|---|---|---|",
        ]
        for row in r.rows:
            trip = f"{row.trip * p.dt:.0f} s" if np.isfinite(row.trip) else "–"
            out.append(
                f"| {row.label} | {cell(row.model_off)} | {cell(row.model_on)} "
                f"| {cell(row.echo_on)} | {trip} |"
            )
    return "\n".join(out) + "\n"
