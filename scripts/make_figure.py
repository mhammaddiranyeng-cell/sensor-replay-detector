"""Draw docs/replay.png: python -m scripts.make_figure (needs matplotlib)."""

import matplotlib.pyplot as plt
import numpy as np

from replaywatch import Detector
from replaywatch.benchmark import commission, watermarks
from replaywatch.simulate import PLANTS, simulate

plant, start, samples = PLANTS["tank"], 600, 1000
run = simulate(plant, watermarks(plant, plant.amplitude, samples, 1, "demo"), "replay", start, seed=7)
detector, score = Detector(commission(plant), plant.hold), []
for i in range(samples):
    detector.update(run.y[i, 0], run.u[i, 0], run.watermark[i, 0])
    score.append(detector.echo_score)
t = np.arange(samples) - start
alarm = t[np.argmax(np.array(score) > detector.h_echo)]

fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5), sharex=True, layout="constrained")
top.plot(t, run.actual[:, 0], color="#c2410c", lw=2, label="Real level")
top.plot(t, run.y[:, 0], color="#1d4ed8", lw=1.2, label="Level the operator sees")
top.axhline(plant.limit, color="#6b7280", ls=":", lw=1.2)
top.text(-195, plant.limit - 3.5, "trip level", color="#4b5563")
top.set_ylabel("Tank level [%]")
top.legend(loc="center left", frameon=False)
bottom.plot(t, score, color="#111827", lw=1.5)
bottom.axhline(detector.h_echo, color="#6b7280", ls=":", lw=1.2)
bottom.text(-195, detector.h_echo + 2, "alarm threshold", color="#4b5563")
bottom.set_ylabel("Echo test score")
bottom.set_xlabel("Seconds since the replay started")
for ax in (top, bottom):
    ax.axvline(0, color="#6b7280", lw=1)
    ax.axvline(alarm, color="#15803d", lw=1.5, ls="--")
    ax.spines[["top", "right"]].set_visible(False)
bottom.text(alarm + 6, max(score) * 0.8, f"alarm after {alarm} s", color="#15803d")
bottom.set_xlim(-200, samples - start)
fig.savefig("docs/replay.png", dpi=130)
