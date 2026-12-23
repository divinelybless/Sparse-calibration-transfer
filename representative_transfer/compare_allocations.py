"""Compare equal-shot phase calibration designs in the two-qubit model."""
import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
SEED = 20261223
REPETITIONS = 400
SHOTS_PER_BLOCK = 200_000
FAILURE_PROB = 0.05
TOLERANCE = 3e-4
ANGLE_CAP = np.pi / 4
SLOPE_CAP = 0.03
OFFSET_CAPS = (0.01, 0.02, 0.03, 0.04, 0.06)

def write_csv(name, records):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def run():
    rng = np.random.default_rng(SEED)
    schedules = np.tile(np.linspace(0, 1, 21), 2)
    representative = np.repeat([0, 1], 21)
    phase = 0.02 + 0.03 * schedules + 0.02 * representative
    a_anchors = np.array([0, 10, 20])
    b_anchors = np.array([21, 31, 41])
    targets = np.setdiff1d(np.flatnonzero(representative == 1), b_anchors)
    actual_bias = np.sin(0.3)**2 * (1 - np.cos(phase[targets]))

    # Both designs have six blocks. Pair the first three A blocks across arms.
    a_counts = rng.binomial(SHOTS_PER_BLOCK, (1 + np.sin(phase[a_anchors])) / 2,
                            size=(REPETITIONS, 2, len(a_anchors)))
    b_counts = rng.binomial(SHOTS_PER_BLOCK, (1 + np.sin(phase[b_anchors])) / 2,
                            size=(REPETITIONS, len(b_anchors)))
    designs = (
        ("A only", a_anchors, a_counts.sum(axis=1), 2 * SHOTS_PER_BLOCK),
        ("A and B", np.r_[a_anchors, b_anchors], np.c_[a_counts[:, 0, :], b_counts],
         SHOTS_PER_BLOCK),
    )
    records, summary = [], []
    for design, anchors, counts, shots in designs:
        total_shots = len(anchors) * shots
        mean = 2 * counts / shots - 1
        radius = np.sqrt(2 * np.log(2 * len(anchors) / FAILURE_PROB) / shots)
        lo = np.maximum(-np.sin(ANGLE_CAP), mean - radius)
        hi = np.minimum(np.sin(ANGLE_CAP), mean + radius)
        anchor_feasible = np.all(lo <= hi, axis=1)
        for offset_cap in OFFSET_CAPS:
            distance = (SLOPE_CAP * np.abs(schedules[:, None] - schedules[anchors]) +
                        offset_cap * (representative[:, None] != representative[anchors]))
            lower = np.maximum(-ANGLE_CAP, np.max(np.arcsin(lo)[:, None, :] - distance, axis=2))
            upper = np.minimum(ANGLE_CAP, np.min(np.arcsin(hi)[:, None, :] + distance, axis=2))
            feasible = anchor_feasible & np.all(lower <= upper + 1e-12, axis=1)
            angles = np.maximum(np.abs(lower[:, targets]), np.abs(upper[:, targets]))
            bounds = np.sin(0.3)**2 * (1 - np.cos(angles))
            worst = bounds.max(axis=1)
            coverage = feasible & np.all(actual_bias <= bounds + 1e-12, axis=1)
            tolerance_met = feasible & (worst <= TOLERANCE)
            for rep in range(REPETITIONS):
                records.append(dict(design=design, offset_cap=offset_cap,
                                    repetition=rep + 1, total_shots=total_shots,
                                    compatible=int(feasible[rep]), coverage=int(coverage[rep]),
                                    tolerance_met=int(tolerance_met[rep]),
                                    worst_bound=float(worst[rep]) if feasible[rep] else ""))
            summary.append(dict(design=design, offset_cap=offset_cap, seed=SEED,
                                repetitions=REPETITIONS, total_shots=total_shots,
                                targets=len(targets), tolerance=TOLERANCE,
                                compatible=int(feasible.sum()), coverage=int(coverage.sum()),
                                tolerance_met=int(tolerance_met.sum()),
                                coverage_and_tolerance=int((coverage & tolerance_met).sum()),
                                median_bound=float(np.median(worst[feasible])) if feasible.any() else "",
                                max_actual_bias=float(actual_bias.max())))
    write_csv("allocation_trials.csv", records)
    write_csv("allocation_summary.csv", summary)

if __name__ == "__main__":
    run()
