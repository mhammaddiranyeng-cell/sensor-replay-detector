# Benchmark

100 simulated trials per cell. A cell shows the share of trials that raised the alarm within 1000 samples and the median delay in seconds. *Trip* is the median time until the real process value passes its trip level.

## flow

Watermark ±1.5 % of actuator range, new sign every 1 s. Standard deviation of the real process value: 0.36 m3/h without it, 0.75 m3/h with it. Ideal echo delay 18 s. Alarms before the event, all trials: 0.

| Scenario | Model test, no watermark | Model test, watermark | Echo test (sensor not live) | Trip |
|---|---|---|---|---|
| Normal operation | – | – | – | – |
| Load upset -5 % | 100% / 2 s | 100% / 2 s | – | – |
| Load upset +20 % | 100% / 0 s | 100% / 0 s | – | – |
| Sensor bias | 100% / 2 s | 100% / 2 s | – | – |
| Replay | 52% / 142 s | 100% / 20 s | 100% / 41 s | 4 s |
| Frozen value | 99% / 21 s | 100% / 12 s | 39% / 17 s | 4 s |
| Forged by simulator | 41% / 116 s | 100% / 43 s | 100% / 23 s | 4 s |
| Covert (reads commands) | – | – | – | 4 s |

## heater

Watermark ±2 % of actuator range, new sign every 3 s. Standard deviation of the real process value: 0.11 degC without it, 0.27 degC with it. Ideal echo delay 64 s. Alarms before the event, all trials: 0.

| Scenario | Model test, no watermark | Model test, watermark | Echo test (sensor not live) | Trip |
|---|---|---|---|---|
| Normal operation | – | – | – | – |
| Load upset -5 % | 100% / 10 s | 100% / 11 s | 1% / 27 s | – |
| Load upset +20 % | 100% / 3 s | 100% / 3 s | – | – |
| Sensor bias | 100% / 0 s | 100% / 0 s | – | – |
| Replay | 7% / 837 s | 100% / 50 s | 100% / 105 s | 81 s |
| Frozen value | 85% / 194 s | 98% / 98 s | 100% / 69 s | 78 s |
| Forged by simulator | 2% / 178 s | 99% / 181 s | 100% / 76 s | 80 s |
| Covert (reads commands) | – | – | – | 81 s |

## tank

Watermark ±2 % of actuator range, new sign every 3 s. Standard deviation of the real process value: 0.10 % without it, 0.24 % with it. Ideal echo delay 66 s. Alarms before the event, all trials: 0.

| Scenario | Model test, no watermark | Model test, watermark | Echo test (sensor not live) | Trip |
|---|---|---|---|---|
| Normal operation | – | – | – | – |
| Load upset -5 % | 100% / 11 s | 100% / 11 s | 3% / 112 s | – |
| Load upset +20 % | 100% / 3 s | 100% / 3 s | – | – |
| Sensor bias | 100% / 0 s | 100% / 0 s | – | – |
| Replay | 2% / 883 s | 100% / 78 s | 100% / 96 s | 254 s |
| Frozen value | 80% / 254 s | 94% / 112 s | 100% / 66 s | 250 s |
| Forged by simulator | 1% / 129 s | 92% / 231 s | 100% / 80 s | 251 s |
| Covert (reads commands) | 5% / 5 s | 5% / 5 s | – | 252 s |
