import csv
import json
from functools import lru_cache

import numpy as np
import pytest

from replaywatch import ArxModel, Detector, DetectorConfig, Verdict, Watermark, fit_arx
from replaywatch.benchmark import commission, first_alarms, watermarks
from replaywatch.cli import main
from replaywatch.design import amplitude_for_delay, expected_delay, signal_per_sample
from replaywatch.simulate import PLANTS, simulate
from replaywatch.watermark import presence

KEY = b"0123456789abcdef"
model_for = lru_cache(lambda name: commission(PLANTS[name]))


def alarms(name, attack="none", marked=True, load=0.0, trials=30, start=600, samples=1300):
    plant = PLANTS[name]
    marks = watermarks(plant, plant.amplitude * marked, samples, trials, "test")
    run = simulate(plant, marks, attack, start, load=load, seed=3)
    detector = Detector(model_for(name), plant.hold)
    echo, model = first_alarms(detector, run)
    return echo, model, detector


# --- watermark ---------------------------------------------------------------


def test_sequence_matches_single_values_from_any_start():
    mark = Watermark(KEY, 1.5, hold=4)
    assert mark.sequence(7, 50).tolist() == [mark.value(k) for k in range(7, 57)]


def test_watermark_depends_on_key_and_loop():
    base = Watermark(KEY, 1, 1).sequence(0, 2000)
    for other in (Watermark(KEY[::-1], 1, 1), Watermark(KEY, 1, 1, "loop-2")):
        assert abs(np.mean(base * other.sequence(0, 2000))) < 0.1


def test_watermark_is_balanced_and_white_across_blocks():
    s = Watermark(KEY, 1, 1).sequence(0, 5000)
    assert abs(s.mean()) < 0.06
    assert abs(np.mean(s[1:] * s[:-1])) < 0.06


def test_key_is_not_in_repr_and_bad_arguments_are_rejected():
    assert "0123" not in repr(Watermark(KEY, 1))
    for kwargs in ({"key": b"short"}, {"hold": 0}, {"amplitude": -1}):
        with pytest.raises(ValueError):
            Watermark(**{"key": KEY, "amplitude": 1, **kwargs})


# --- model -------------------------------------------------------------------


def test_fit_recovers_a_known_system():
    rng = np.random.default_rng(0)
    u, y = rng.choice([-1.0, 1.0], 6000), np.zeros(6000)
    for t in range(4, 6000):
        y[t] = 2 + 1.2 * y[t - 1] - 0.4 * y[t - 2] + 0.5 * u[t - 3] + 0.2 * u[t - 4]
        y[t] += 0.1 * rng.standard_normal()
    m = fit_arx(u, y)
    assert (len(m.a), m.delay) == (2, 3)
    assert np.allclose([*m.a, *m.b, m.c], [1.2, -0.4, 0.5, 0.2, 2], atol=0.05)
    assert m.sigma == pytest.approx(0.1, rel=0.05)


def test_input_effect_is_the_watermark_part_of_the_prediction():
    m = ArxModel((0.5,), (0.3, 0.1), 0.0, 2, 1.0)
    rng = np.random.default_rng(1)
    u, d, y = rng.normal(size=(3, 50))
    difference = m.residuals(u - d, y) - m.residuals(u, y)
    assert np.allclose(difference, m.input_effect(d)[m.lag :])


def test_heater_dead_time_is_found():
    assert model_for("heater").delay == PLANTS["heater"].dead_samples + 1


@pytest.mark.parametrize(
    "u, y, message",
    [
        (np.zeros(50), np.zeros(50), "too short"),
        (np.zeros(500), np.zeros(500), "never moves"),
        (np.full(500, np.nan), np.zeros(500), "missing"),
        (np.zeros(500), np.zeros(400), "same length"),
    ],
)
def test_fit_rejects_unusable_logs(u, y, message):
    with pytest.raises(ValueError, match=message):
        fit_arx(u, y)


# --- detector ----------------------------------------------------------------


def test_online_residuals_match_the_batch_formula():
    m = model_for("tank")
    run = simulate(PLANTS["tank"], watermarks(PLANTS["tank"], 2, 200, 1, "x"), seed=4)
    config = DetectorConfig(gain_window=1e12)
    d = Detector(m, 3, config)
    for t in range(200):
        d.update(run.y[t, 0], run.u[t, 0], run.watermark[t, 0])
    # With no forgetting, the denominator is the sum of squared watermark effects.
    effect = m.input_effect(run.watermark[:, 0])[m.lag :]
    assert d._den * 1e12 == pytest.approx(np.sum(effect**2), rel=1e-6)


@pytest.mark.parametrize("name", PLANTS)
def test_quiet_and_gain_near_one_in_normal_operation(name):
    echo, model, d = alarms(name)
    assert (echo < 0).all() and (model < 0).all()
    assert np.median(d.echo_gain) == pytest.approx(1, abs=0.1)


@pytest.mark.parametrize("name", PLANTS)
def test_replay_is_found_with_the_watermark(name):
    echo, _, d = alarms(name, "replay")
    assert (echo >= 600).all()
    assert np.median(d.echo_gain) < 0.35


@pytest.mark.parametrize("name", PLANTS)
def test_replay_is_mostly_missed_without_the_watermark(name):
    echo, model, _ = alarms(name, "replay", marked=False)
    assert (echo < 0).all()
    assert np.mean(model >= 0) < 0.6


def test_own_simulator_does_not_help_the_attacker():
    assert (alarms("tank", "forge", marked=False)[1] < 0).mean() > 0.9
    assert (alarms("tank", "forge")[0] >= 600).all()


def test_bias_is_a_process_change_with_a_live_echo():
    echo, model, _ = alarms("tank", "bias")
    assert (model >= 600).all()
    assert np.mean(echo >= 0) <= 0.1


def test_large_load_upset_is_not_blamed_on_the_sensor():
    echo, model, _ = alarms("tank", load=20.0)
    assert (model >= 600).all()
    assert np.mean(echo >= 0) <= 0.1


def test_known_limit_covert_attacker_is_not_seen():
    echo, _, d = alarms("tank", "covert")
    assert (echo < 0).all()
    assert np.median(d.echo_gain) == pytest.approx(1, abs=0.15)


def test_false_alarm_rate_respects_the_threshold():
    """Ideal white residuals: mean time to false alarm must be at least the target."""
    m = ArxModel((0.0,), (1.0,), 0.0, 1, 1.0)
    target, trials, samples = 300, 200, 1500
    rng = np.random.default_rng(5)
    signs = rng.choice([-1.0, 1.0], (samples, trials))
    d = Detector(m, 1, DetectorConfig(false_alarm_samples=target))
    echo, model = np.full(trials, samples), np.full(trials, samples)
    previous = np.zeros(trials)
    for t in range(samples):
        d.update(previous + rng.standard_normal(trials), signs[t], signs[t])
        previous = signs[t]
        echo[(echo == samples) & d.echo_alarm] = t
        model[(model == samples) & d.model_alarm] = t
    # Runs without an alarm count as `samples`, which can only lower the mean.
    assert echo.mean() >= target
    assert model.mean() >= target


def test_gap_and_reset():
    m = model_for("tank")
    run = simulate(PLANTS["tank"], watermarks(PLANTS["tank"], 2, 900, 1, "g"), "replay", 400, seed=2)
    d = Detector(m, 3)
    for t in range(900):
        if t == 420:
            d.skip_gap()
        if 420 <= t < 430:
            continue
        d.update(run.y[t, 0], run.u[t, 0], run.watermark[t, 0])
    assert d.verdict is Verdict.SENSOR_NOT_LIVE
    d.reset()
    assert d.verdict is Verdict.OK and np.isnan(d.echo_gain)


# --- design ------------------------------------------------------------------


def test_design_round_trip_and_scaling():
    m = model_for("tank")
    a = amplitude_for_delay(m, 120, 3, 1e6)
    assert expected_delay(m, a, 3, 1e6) == pytest.approx(120)
    assert expected_delay(m, 2 * a, 3, 1e6) == pytest.approx(30)
    assert expected_delay(m, 0, 3, 1e6) == float("inf")


@pytest.mark.parametrize("hold", [1, 3, 5])
def test_signal_formula_matches_a_long_sequence(hold):
    m = model_for("heater")
    effect = m.input_effect(Watermark(KEY, 1, hold).sequence(0, 30000))
    assert signal_per_sample(m, hold) == pytest.approx(np.mean(effect**2) / m.sigma**2, rel=0.06)


def test_measured_delay_is_near_the_ideal():
    plant = PLANTS["tank"]
    echo, _, _ = alarms("tank", "forge")
    ideal = expected_delay(model_for("tank"), plant.amplitude, plant.hold, 1e6)
    assert 0.7 * ideal < np.mean(echo - 600) < 2 * ideal


# --- simulator and CLI -------------------------------------------------------


def test_attack_hides_a_real_overflow():
    plant = PLANTS["tank"]
    run = simulate(plant, watermarks(plant, 2, 1400, 5, "o"), "replay", 600)
    assert (run.actual[-1] > plant.limit).all()
    assert np.abs(run.y[600:] - plant.setpoint).max() < 5


def test_simulator_rejects_bad_attacks():
    with pytest.raises(ValueError, match="unknown attack"):
        simulate(PLANTS["tank"], np.zeros((5, 1)), "magic")
    with pytest.raises(ValueError, match="recorded"):
        simulate(PLANTS["tank"], np.zeros((5, 1)), "replay", 0)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REPLAYWATCH_KEY", KEY.decode())
    assert main(["simulate", "fit.csv", "--samples", "4000", "--amplitude", "6"]) == 0
    assert main(["fit", "fit.csv", "--amplitude", "2", "--hold", "3"]) == 0
    return tmp_path


def test_cli_workflow(workspace, capsys, monkeypatch):
    assert "0123456789" not in (workspace / "model.json").read_text()
    assert main(["design", "model.json"]) == 0
    main(["simulate", "ok.csv", "--k0", "50000", "--seed", "8"])
    assert main(["monitor", "ok.csv"]) == 0
    main(["simulate", "bad.csv", "--k0", "50000", "--seed", "8", "--attack", "replay"])
    capsys.readouterr()
    assert main(["monitor", "bad.csv"]) == 1
    assert "worst: SENSOR_NOT_LIVE" in capsys.readouterr().out
    # With the wrong key an "OK" would mean nothing, so it must be refused.
    monkeypatch.setenv("REPLAYWATCH_KEY", "another-key-0123456")
    assert main(["monitor", "ok.csv"]) == 2
    assert "does not contain this watermark" in capsys.readouterr().err


def test_presence():
    mark = Watermark(KEY, 2, 3).sequence(0, 900)
    noise = np.random.default_rng(0).normal(0, 0.3, 900)
    assert presence(50 + noise + mark, mark) == pytest.approx(1, abs=0.05)
    assert abs(presence(50 + noise, mark)) < 0.05
    assert np.isnan(presence(mark[:9], mark[:9]))


def test_cli_survives_missing_samples(workspace, capsys):
    main(["simulate", "ok.csv", "--k0", "9000", "--seed", "8"])
    rows = list(csv.reader(open("ok.csv")))
    rows[500][2] = ""
    del rows[900:905]
    with open("gaps.csv", "w", newline="") as handle:
        csv.writer(handle).writerows(rows)
    capsys.readouterr()
    assert main(["monitor", "gaps.csv"]) == 0
    assert "gaps: 2" in capsys.readouterr().out


def test_cli_errors(workspace, capsys, monkeypatch):
    (workspace / "cols.csv").write_text("k,u\n1,2\n")
    assert main(["monitor", "cols.csv"]) == 2
    (workspace / "back.csv").write_text("k,u,y\n5,50,50\n4,50,50\n")
    assert main(["monitor", "back.csv"]) == 2
    (workspace / "empty.csv").write_text("k,u,y\n")
    assert main(["fit", "empty.csv", "--amplitude", "2", "--hold", "3"]) == 2
    monkeypatch.delenv("REPLAYWATCH_KEY")
    assert main(["monitor", "fit.csv"]) == 2
    assert "REPLAYWATCH_KEY" in capsys.readouterr().err


def test_demo_runs(capsys):
    assert main(["demo"]) == 0
    assert "SENSOR_NOT_LIVE" in capsys.readouterr().out


def test_model_json_round_trip():
    m = model_for("flow")
    assert ArxModel.from_dict(json.loads(json.dumps(m.to_dict()))) == m
