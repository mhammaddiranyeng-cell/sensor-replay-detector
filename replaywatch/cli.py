"""Command line: demo, simulate, fit, design, monitor, benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from .benchmark import DEMO_KEY, PLANTS, commission, run_all, to_markdown
from .design import amplitude_for_delay, expected_delay
from .detector import Detector, DetectorConfig, Verdict
from .model import ArxModel, fit_arx
from .simulate import ATTACKS, simulate
from .watermark import Watermark, presence

KEY_VARIABLE = "REPLAYWATCH_KEY"


def _key() -> bytes:
    value = os.environ.get(KEY_VARIABLE)
    if not value:
        raise ValueError(f"set {KEY_VARIABLE} to the watermark key (16+ characters)")
    return value.encode()


def read_log(path: str) -> list[tuple[int, float, float]]:
    """Rows of (k, u, y). An empty or non-numeric u or y becomes NaN."""

    def number(text: str | None) -> float:
        try:
            return float(text or "nan")
        except ValueError:
            return math.nan

    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"k", "u", "y"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing column(s) {', '.join(sorted(missing))}")
        try:
            return [(int(row["k"]), number(row["u"]), number(row["y"])) for row in reader]
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path}: column k must hold integers ({error})") from None


def cmd_simulate(args) -> int:
    plant = PLANTS[args.plant]
    amplitude = plant.amplitude if args.amplitude is None else args.amplitude
    mark = Watermark(_key(), amplitude, plant.hold, args.loop_id)
    run = simulate(
        plant, mark.sequence(args.k0, args.samples)[:, None], args.attack, args.start, seed=args.seed
    )
    with open(args.out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["k", "u", "y"])
        for t in range(args.samples):
            writer.writerow([args.k0 + t, f"{run.u[t, 0]:.6f}", f"{run.y[t, 0]:.6f}"])
    print(f"wrote {args.samples} samples to {args.out} (hold {plant.hold}, amplitude {amplitude:g})")
    return 0


def cmd_fit(args) -> int:
    rows = read_log(args.log)
    if any(b[0] - a[0] != 1 for a, b in zip(rows, rows[1:])):
        raise ValueError("commissioning log must have consecutive sample counters")
    _, u, y = (np.array(c, float) for c in zip(*rows)) if rows else (None, np.empty(0), np.empty(0))
    model = fit_arx(u, y)
    data = {
        "loop_id": args.loop_id,
        "amplitude": args.amplitude,
        "hold": args.hold,
        "model": model.to_dict(),
    }
    Path(args.out).write_text(json.dumps(data, indent=2) + "\n")
    print(
        f"order {len(model.a)}, delay {model.delay} samples, "
        f"prediction error {model.sigma:.4g} -> {args.out}"
    )
    return 0


def cmd_design(args) -> int:
    data = json.loads(Path(args.model).read_text())
    model, target = ArxModel.from_dict(data["model"]), args.false_alarm_samples
    now = expected_delay(model, data["amplitude"], data["hold"], target)
    print(f"current: amplitude {data['amplitude']:g}, hold {data['hold']} -> {now:.0f} samples")
    print("\nIdeal detection delay (samples) -> amplitude needed")
    delays = (30, 60, 120, 300, 600)
    print("hold  " + "".join(f"{d:>8}" for d in delays))
    for hold in (1, 2, 3, 5):
        cells = (amplitude_for_delay(model, d, hold, target) for d in delays)
        print(f"{hold:>4}  " + "".join(f"{a:8.2f}" for a in cells))
    return 0


def cmd_monitor(args) -> int:
    data = json.loads(Path(args.model).read_text())
    mark = Watermark(_key(), data["amplitude"], data["hold"], data["loop_id"])
    detector = Detector(
        ArxModel.from_dict(data["model"]),
        data["hold"],
        DetectorConfig(false_alarm_samples=args.false_alarm_samples),
    )
    rows = read_log(args.log)
    inside = [(k, u) for k, u, _ in rows if args.u_min < u < args.u_max]
    share = presence([u for _, u in inside], [mark.value(k) for k, _ in inside])
    if share < 0.5:
        raise ValueError(
            f"the logged command does not contain this watermark (match {share:.2f}): "
            "wrong key, loop id, hold or sample counter, or the watermark is not being sent"
        )
    if math.isnan(share):
        print("warning: log too short to confirm that the watermark is being sent")
    last_k, gaps, state, worst = None, 0, Verdict.OK, Verdict.OK
    for k, u, y in rows:
        if last_k is not None and k <= last_k:
            raise ValueError(f"sample counter went from {last_k} to {k}; it must always increase")
        bad = not (math.isfinite(u) and math.isfinite(y))
        if bad or (last_k is not None and k != last_k + 1):
            gaps += 1
            detector.skip_gap()
        last_k = k
        if bad:
            continue
        # At an actuator limit the watermark may have been cut off: expect no echo.
        clipped = u <= args.u_min or u >= args.u_max
        detector.update(y, u, 0.0 if clipped else mark.value(k))
        if detector.verdict != state:
            state = detector.verdict
            print(f"k={k}  {state.value}  echo gain {detector.echo_gain:.2f}")
            if state is Verdict.SENSOR_NOT_LIVE or worst is Verdict.OK:
                worst = state
    print(f"final: {state.value}, worst: {worst.value}, gaps: {gaps}")
    return 0 if worst is Verdict.OK else 1


def cmd_demo(args) -> int:
    plant = PLANTS[args.plant]
    model = commission(plant)
    start, samples = 600, 1000
    mark = Watermark(DEMO_KEY, plant.amplitude, plant.hold, "demo")
    run = simulate(plant, mark.sequence(0, samples)[:, None], args.attack, start, seed=args.seed)
    detector = Detector(model, plant.hold)
    print(f"{plant.name}: attack '{args.attack}' starts at t=0, trip level {plant.limit:g} {plant.unit}\n")
    print(f"{'t [s]':>6} {'operator sees':>14} {'real value':>11} {'echo gain':>10}  verdict")
    state, tripped = Verdict.OK, False
    for t in range(samples):
        real = run.actual[t, 0]
        detector.update(run.y[t, 0], run.u[t, 0], run.watermark[t, 0])
        now_tripped = tripped or real > plant.limit
        if t < start - 100:
            continue
        note = "  <- real value passes trip level" if now_tripped and not tripped else ""
        if (t - start) % 50 == 0 or detector.verdict != state or note:
            state = detector.verdict
            print(
                f"{(t - start) * plant.dt:>6.0f} {run.y[t, 0]:>14.1f} {real:>11.1f} "
                f"{detector.echo_gain:>10.2f}  {state.value}{note}"
            )
        tripped = now_tripped
    return 0


def cmd_benchmark(args) -> int:
    report = to_markdown(run_all(args.plants, args.trials, args.jobs), args.trials)
    if args.out:
        Path(args.out).write_text(report)
        print(f"wrote {args.out}")
    else:
        print(report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="replaywatch", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("demo", help="watch one attack on a simulated loop")
    p.add_argument("--plant", choices=PLANTS, default="tank")
    p.add_argument("--attack", choices=ATTACKS, default="replay")
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(run=cmd_demo)

    p = commands.add_parser("simulate", help="write a simulated k,u,y log")
    p.add_argument("out")
    p.add_argument("--plant", choices=PLANTS, default="tank")
    p.add_argument("--attack", choices=ATTACKS, default="none")
    p.add_argument("--start", type=int, default=1000, help="attack start, in samples")
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--k0", type=int, default=0, help="first sample counter")
    p.add_argument("--amplitude", type=float)
    p.add_argument("--loop-id", default="loop-1")
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(run=cmd_simulate)

    p = commands.add_parser("fit", help="identify the loop from a commissioning log")
    p.add_argument("log")
    p.add_argument("--out", default="model.json")
    p.add_argument("--amplitude", type=float, required=True, help="watermark used in operation")
    p.add_argument("--hold", type=int, required=True)
    p.add_argument("--loop-id", default="loop-1")
    p.set_defaults(run=cmd_fit)

    p = commands.add_parser("design", help="amplitude needed for a detection delay")
    p.add_argument("model")
    p.add_argument("--false-alarm-samples", type=float, default=1e6)
    p.set_defaults(run=cmd_design)

    p = commands.add_parser("monitor", help="check a log; exit code 1 on any alarm")
    p.add_argument("log")
    p.add_argument("--model", default="model.json")
    p.add_argument("--false-alarm-samples", type=float, default=1e6)
    p.add_argument("--u-min", type=float, default=0.0)
    p.add_argument("--u-max", type=float, default=100.0)
    p.set_defaults(run=cmd_monitor)

    p = commands.add_parser("benchmark", help="all attacks, with and without the watermark")
    p.add_argument("--plants", nargs="+", choices=PLANTS, default=list(PLANTS))
    p.add_argument("--trials", type=int, default=100)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out")
    p.set_defaults(run=cmd_benchmark)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except (ValueError, OSError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
