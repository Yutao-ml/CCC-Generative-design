"""Audit the S forecasts against the ordered fields and six-step FE histories."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "data" / "cohort_s"
FITS = ("adjacent71", "matched_revised71", "revised71", "directional72", "original21")
N = 2048
IDS = [f"S{i:04d}" for i in range(1, N + 1)]
HISTORY = ["id", "time_ms", "Tmax_C", "Tmin_C", "range_K", "Jmean_A_cm2", "Jmax_A_cm2"]
PREDICTIONS = ["id", "fields_sha256"] + [
    f"{key}_{endpoint}" for key in FITS for endpoint in ("J_A_cm2", "I_K_s")
]


def read_csv(path, expected=None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if expected is not None and header != expected:
            raise ValueError(f"Unexpected columns in {path.name}")
        rows = list(reader)
    if any(len(row) != len(header) for row in rows):
        raise ValueError(f"Invalid record length in {path.name}")
    return header, rows


def observed(rows, ids=IDS):
    if [r[0] for r in rows] != [k for k in ids for _ in range(6)]:
        raise ValueError("Incomplete or reordered FE history")
    a = np.asarray([r[1:] for r in rows], dtype=np.float64).reshape(len(ids), 6, 6)
    if not np.isfinite(a).all() or not (a[:, :, 0] == np.arange(6) * 10).all():
        raise ValueError("Invalid time grid or nonfinite entry")
    dt = a[:, :, 1] - a[:, :, 2]
    if (dt < -1e-8).any() or (a[:, :, 5] < a[:, :, 4] - 1e-7).any():
        raise ValueError("Extrema are inconsistent")
    np.testing.assert_allclose(dt, a[:, :, 3], rtol=0, atol=1e-8)
    # J is the spatial maximum at 20 ms. Convert each time step to seconds.
    y = np.column_stack((a[:, 2, 5], np.trapezoid(dt, dx=0.010, axis=1)))
    if (y <= 0).any() or (np.var(y, axis=0) == 0).any():
        raise ValueError("Invalid response range")
    return y


def linked_fields(folder, rows):
    expected = [f"draw_{i:02d}.npz" for i in range(1, 33)]
    if sorted(f.name for f in folder.glob("draw_*.npz")) != expected:
        raise ValueError("Unexpected draw archive list")
    seen = set()
    for part, name in enumerate(expected):
        with np.load(folder / name, allow_pickle=False) as shard:
            fields = shard["fields"]
        if fields.shape != (64, 4, 100, 100) or fields.dtype != np.uint8:
            raise ValueError(f"Invalid field array in {name}")
        for offset, stack in enumerate(fields):
            row = rows[64 * part + offset]
            if sha256(stack.tobytes(order="C")).hexdigest() != row[1]:
                raise ValueError(f"Array digest mismatch for {row[0]}")
            seen.update(sha256(section.tobytes()).digest() for section in stack)
    if len(seen) != 4 * N:
        raise ValueError("Repeated section in S")


def bootstrap(y, pred):
    """Fixed-fit percentile intervals, using identical sampled rows for both outputs."""
    rng = np.random.default_rng(49491)
    scores = []
    for _ in range(40):
        ix = rng.integers(0, len(y), size=(250, len(y)))
        sample = y[ix]
        sst = ((sample - sample.mean(1, keepdims=True)) ** 2).sum(1)
        if (sst == 0).any():
            raise ValueError("Constant endpoint in a bootstrap sample")
        scores.append(1 - ((sample - pred[ix]) ** 2).sum(1) / sst)
    return np.quantile(np.vstack(scores), [0.025, 0.975], axis=0)


def metrics(y, pred):
    if y.shape != pred.shape or not np.isfinite(pred).all():
        raise ValueError("Missing or nonfinite predictions")
    err = pred - y
    r2 = 1 - (err ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    idx = np.argmax(y[:, 0])
    return dict(zip(
        ("r2_J", "r2_I", "mae_J_A_cm2", "mae_I_K_s", "rmse_J_A_cm2", "rmse_I_K_s",
         "nonpositive_J", "nonpositive_I", "largest_J_row", "largest_J_A_cm2",
         "forecast_at_largest_J_A_cm2"),
        [*r2, *np.mean(abs(err), axis=0), *np.sqrt(np.mean(err ** 2, axis=0)),
         *(pred <= 0).sum(axis=0), idx + 1, y[idx, 0], pred[idx, 0]], strict=True))


def audit(folder=DATA, intervals=False):
    _, rows = read_csv(folder / "predictions.csv", PREDICTIONS)
    if [r[0] for r in rows] != IDS:
        raise ValueError("Unexpected prediction IDs")
    linked_fields(folder, rows)
    y = observed(read_csv(folder / "S_history.csv", HISTORY)[1])
    forecasts = np.asarray([r[2:] for r in rows], float).reshape(N, len(FITS), 2)
    header, scores = read_csv(folder / "scores.csv")
    results = {}
    for j, (fit, values) in enumerate(zip(FITS, scores, strict=True)):
        role = "candidate" if j == 0 else "control"
        rec = dict(zip(header, values, strict=True))
        if (rec["group"], rec["fit"], rec["role"], int(rec["n"])) != ("S", fit, role, N):
            raise ValueError(f"Incorrect role or cohort for {fit}")
        pred = forecasts[:, j]
        measured = metrics(y, pred)
        if intervals:
            ci = bootstrap(y, pred)
            for i, endpoint in enumerate(("J", "I")):
                measured[f"r2_{endpoint}_p025"] = ci[0, i]
                measured[f"r2_{endpoint}_p975"] = ci[1, i]
        for key, value in measured.items():
            np.testing.assert_allclose(value, float(rec[key]), atol=1e-10, rtol=1e-10,
                                       err_msg=f"{fit} {key}")
        results[fit] = measured
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="Verify 10,000 case resamples per fit")
    records = audit(intervals=parser.parse_args().bootstrap)
    print("S: 2,048 complete stacks, 8,192 distinct sections, 12,288 FE time points")
    print("Fit                     Role             R2(J)       R2(I)")
    for fit, r in records.items():
        role = "candidate" if fit == FITS[0] else "control"
        print(f"{fit:<24}{role:<12}{r['r2_J']:12.6f}{r['r2_I']:12.6f}")
    r = records[FITS[0]]
    met = (min(r["r2_J"], r["r2_I"]) >= 0.60 and r["nonpositive_J"] == r["nonpositive_I"] == 0)
    print("Verified archived S scores. Candidate met joint criterion:", bool(met))


if __name__ == "__main__":
    main()
