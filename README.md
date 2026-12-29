# sensor-replay-detector

[![CI](https://github.com/mhammaddiranyeng-cell/sensor-replay-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/mhammaddiranyeng-cell/sensor-replay-detector/actions/workflows/ci.yml)

Detects when the sensor values on a control loop are a recording or a forgery instead of the live process.

Stuxnet recorded normal sensor data, played it back to the operators, and damaged the machines behind that picture. An anomaly detector has little to work with in this case, because the replayed data really is normal data.

This project adds a small secret signal (a *watermark*) to the actuator command and checks that the sensor reacts to it. Old recordings do not contain today's secret.

![A tank overflows while the operator sees a steady level; the detector raises an alarm after 84 seconds](docs/replay.png)

*Simulated tank. The attacker opens the inlet by 15 % and replays old level readings.*

## How it works

```mermaid
flowchart LR
    PI[PI controller] --> S((+))
    K["Watermark<br/>HMAC-SHA256(key, counter)"] --> S
    S -->|command u| A{{Attacker}}
    A --> P[Real process]
    P --> A
    A -->|measurement y| PI
    S -. u .-> D[Detector]
    K -. watermark .-> D
    A -. y .-> D
    D --> V[OK / PROCESS_CHANGE / SENSOR_NOT_LIVE]
```

1. **Watermark.** Every few samples the command moves up or down by about 2 %. The direction comes from HMAC-SHA256 of a sample counter, so it cannot be predicted without the key.
2. **Model.** A short commissioning log is used to fit an ARX model that predicts the next measurement. Order and dead time are chosen by BIC.
3. **Echo test.** The model says how much the watermark should have moved the sensor. A sequential test (CUSUM) compares "the response is there" with "the response is missing". If it is missing, the verdict is `SENSOR_NOT_LIVE`.
4. **Model test.** Three more CUSUMs watch for any shift or extra spread in the prediction error. If only these fire, the sensor is live but the process changed: `PROCESS_CHANGE`.

The alarm threshold comes from the false-alarm rate you ask for. By default each test is set for at least one million samples between false alarms on average. This assumes white Gaussian prediction errors.

## Results

100 simulated trials per cell: share of trials with an alarm / median delay. The full tables, including a flow loop, are in [docs/BENCHMARK.md](docs/BENCHMARK.md).

**Tank level loop** (watermark ±2 %, the tank reaches its trip level after about 250 s)

| Scenario | Model test, no watermark | Model test, watermark | Echo test |
|---|---|---|---|
| Normal operation | – | – | – |
| Load upset +20 % | 100% / 3 s | 100% / 3 s | – |
| Sensor bias | 100% / 0 s | 100% / 0 s | – |
| Replay | **2%** / 883 s | 100% / 78 s | **100% / 96 s** |
| Frozen value | 80% / 254 s | 94% / 112 s | 100% / 66 s |
| Forged by the attacker's own simulator | **1%** / 129 s | 92% / 231 s | **100% / 80 s** |
| Covert (attacker reads the commands) | 5% / 5 s | 5% / 5 s | **–** |

What this shows:

- Without the watermark, replayed and forged data is almost never noticed on this loop.
- The two tests answer different questions. A load upset or a biased sensor breaks the model but still carries the echo, so it is not reported as a dead sensor.
- The watermark has a price. The real tank level varies by 0.24 % (standard deviation) instead of 0.10 %, and the actuator moves more.

## Limits

- **An attacker who reads the live commands and has a good process model is not detected** (the "covert" row). The echo test needs the command channel to be unreadable to the attacker, for example encrypted between controller and actuator.
- **Speed.** The heater reaches its trip level in about 80 s and the echo alarm for a replay takes about 105 s. The flow loop trips in 4 s, before any test here can react. This is a monitoring tool and does not replace an independent safety system.
- **Small upsets can be misread.** After a 5 % load change, 3 of 100 tank trials and 1 of 100 heater trials were wrongly reported as `SENSOR_NOT_LIVE`.
- When the command sits at 0 or 100 %, the watermark is cut off and gives no evidence. On the flow loop, a frozen sensor drives the controller to its limit, and the echo test finds only 39% of these cases (the model test finds all of them).
- One model covers one operating point. Refit after a change of setpoint or equipment.
- All results come from simulation. It has not been tested on a real plant. Try it on a test rig first, and only with the approval of the people responsible for the process.

## Quick start

```bash
git clone https://github.com/mhammaddiranyeng-cell/sensor-replay-detector
cd sensor-replay-detector
pip install -r requirements.txt
python -m replaywatch demo                    # also: --plant heater --attack forge
```

```
 t [s]  operator sees  real value  echo gain  verdict
     0           49.9        50.1       0.97  OK
    50           50.0        61.4       0.86  OK
    54           50.2        61.9       0.80  SENSOR_NOT_LIVE
   100           49.8        68.8       0.72  SENSOR_NOT_LIVE
   ...
   289           49.7        80.1       0.48  SENSOR_NOT_LIVE  <- real value passes trip level
```

*Echo gain* is a slow average of how much of the expected response is present: 1 is live, 0 is not.

### With log files

Logs are CSV files with `k` (sample counter, never restarts), `u` (command, watermark included) and `y` (measurement).

```bash
export REPLAYWATCH_KEY="$(openssl rand -hex 32)"

# 1. Commissioning run with a larger watermark, then fit the model
python -m replaywatch simulate commissioning.csv --samples 4000 --amplitude 6
python -m replaywatch fit commissioning.csv --amplitude 2 --hold 3 --out model.json

# 2. What amplitude does a given detection delay need?
python -m replaywatch design model.json

# 3. Check a log. Exit code: 0 clean, 1 alarm, 2 error
python -m replaywatch simulate today.csv --k0 100000 --attack replay --seed 8
python -m replaywatch monitor today.csv --model model.json
```

`monitor` first checks that the logged command really contains the watermark. With a wrong key it stops with an error, because an "OK" would mean nothing.

### In your own code

```python
from replaywatch import Detector, Watermark, fit_arx

mark = Watermark(key, amplitude=2.0, hold=3, loop_id="LIC-101")
detector = Detector(fit_arx(u_log, y_log), hold=3)

# in the control loop, once per sample k
u = controller(y) + mark.value(k)
detector.update(y, u, mark.value(k))
print(detector.verdict, detector.echo_gain)
```

If the command is clipped, pass the part of the watermark that was really sent.

## Reproduce

```bash
pytest -q
python -m replaywatch benchmark --jobs 3 --out docs/BENCHMARK.md
```

## Background

The watermark idea comes from Y. Mo and B. Sinopoli, *Secure Control Against Replay Attacks* (2009). The CUSUM threshold bound is from G. Lorden, *Procedures for Reacting to a Change in Distribution* (1971). This project adds a keyed watermark, a model fitted from logs, the echo test that separates a dead sensor from a process upset, and a design table for choosing the amplitude.

## Tech

Python · NumPy · system identification (ARX) · sequential detection (CUSUM) · HMAC-SHA256 · ICS/OT security · pytest · GitHub Actions
