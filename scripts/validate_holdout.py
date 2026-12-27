"""One locked test on 60 additional, section-disjoint assemblies from the same library."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from validate_surrogate import (ROOT, TARGETS, differentiable_volume_fingerprint, fit,
                                held_out_decisions, load_data, read_csv, score)


def inputs(root):
    data = root / "data"
    check = data / "validation"
    source = read_csv(check / "holdout_sources.csv")
    training = read_csv(data / "agent/section_sources.csv")
    excluded = {int(r["source_file"].split("_")[1]) for r in training}
    excluded.update({5805, 3514, 7857, 7171, 596})  # ET and CM sections
    pool = sorted(set(range(1, 10001)) - excluded)
    chosen = np.random.default_rng(1729).choice(pool, 240, replace=False)
    names = [f"NEW_{i:03d}" for i in range(1, 61)]
    if [(r["record_id"], int(r["section"]), int(r["library_id"])) for r in source] != [
            (names[i // 4], i % 4 + 1, n) for i, n in enumerate(chosen)]:
        raise ValueError("Unexpected holdout or section order")
    with np.load(check / "holdout_inputs.npz", allow_pickle=False) as packed:
        a = packed["intensity_millionths"][packed["level_index"]] / 1e6
    if a.shape != (60, 4, 100, 100) or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError("Unexpected holdout tensor")
    def fingerprints(tensor):
        return {hashlib.sha256(v.astype("<f8").tobytes()).digest() for v in tensor.reshape(-1, 100, 100)}
    seen = fingerprints(a)
    if len(seen) != 240:
        raise ValueError("Duplicate holdout fields")
    for p in (data / "agent").glob("section_fields_*.npz"):
        with np.load(p, allow_pickle=False) as train:
            if fingerprints(train["fields"]) & seen:
                raise ValueError("Shared section between development and evaluation")
    with torch.no_grad():
        encoded = differentiable_volume_fingerprint(torch.from_numpy(a).float().reshape(-1, 1, 100, 100))
    return names, encoded.numpy().astype(float)


def responses(root, names):
    tables = root / "data"
    rows = read_csv(tables / "validation/holdout_history.csv")
    old = read_csv(tables / "responses/thermal_history.csv")
    controls = ["SRS_001", "SYS_094", "ET_selected"]
    if len(rows) != 378 or set(r["record_id"] for r in rows) != set(names + controls):
        raise ValueError("Expected 60 new cases and three repeat solves")
    def series(data, name):
        raw = [r for r in data if r["record_id"] == name]
        arr = np.array([[float(r[k]) for k in ("time_ms", "Tmax_C", "Tmin_C", "DeltaT_K",
                                                "Jmean_A_cm2", "Jmax_A_cm2")] for r in raw])
        if not np.isfinite(arr).all() or not np.array_equal(arr[:, 0], np.arange(0, 51, 10)):
            raise ValueError("Nonfinite values or unexpected time grid")
        np.testing.assert_allclose(arr[:, 1] - arr[:, 2], arr[:, 3], atol=1e-8, rtol=1e-9)
        if (arr[:, 3] < -1e-8).any() or (arr[:, 5] < arr[:, 4]).any() or (arr[:, 4] < 0).any():
            raise ValueError("Unexpected extrema")
        return arr
    for name in controls:
        np.testing.assert_allclose(series(rows, name), series(old, name), rtol=1e-6, atol=1e-6)
    return np.array([[a[2, 5], np.trapezoid(a[:, 3], x=a[:, 0] / 1000)]
                     for a in (series(rows, name) for name in names)])


def run(root, out):
    _, _, x, y = load_data(root)
    names, xx = inputs(root)
    cfg, refit = [json.loads((root / "configs" / filename).read_text("utf8"))["parameters"]
                  for filename in ("agent_training.json", "agent_refit.json")]
    differences = {k for k in set(cfg) | set(refit) if cfg.get(k) != refit.get(k)}
    if differences - {"physics_rff_gamma", "physics_ridge"}:
        raise ValueError("Only gamma and ridge may differ")
    train, test = np.arange(len(y)), np.arange(len(y), len(y) + len(xx))
    # No test response is supplied to either fit. Both predictions precede reading the labels.
    estimates = {label: fit(np.vstack((x, xx)), y, train, test, settings)
                 for label, settings in (("original", cfg), ("refit", refit))}
    truth = responses(root, names)
    report = {"development": len(y), "new": len(names), "repeated_controls": 3,
              "scope": "Same-library simulation holdout. Each score uses all 60 new assemblies."}
    # Paired record bootstrap, conditional on the two fitted ensembles.
    indices = np.random.default_rng(1729).integers(0, len(names), size=(5000, len(names)))
    report["paired_mae_decrease"] = {}
    for j, target in enumerate(TARGETS):
        difference = (np.abs(truth[:, j] - estimates["original"][0][:, j])
                      - np.abs(truth[:, j] - estimates["refit"][0][:, j]))
        report["paired_mae_decrease"][target] = {
            "original_minus_refit": float(difference.mean()),
            "percentile_95": np.quantile(difference[indices].mean(axis=1), [0.025, 0.975]).tolist()}
    records = [dict(record_id=k, Jmax_A_cm2=float(a), temperature_range_integral_K_s=float(b))
               for k, (a, b) in zip(names, truth)]
    for label, (pred, spread) in estimates.items():
        stats = {k: score(truth[:, j], pred[:, j], spread[:, j], y[:, j].mean(), np.median(y[:, j]))
                 for j, k in enumerate(TARGETS)}
        ranking, decisions = held_out_decisions(truth, pred, spread, cfg, [np.arange(len(names))], names)
        stats["selection"] = ranking["fold_mean"]
        report[label] = stats
        for i, row in enumerate(records):
            for j, k in enumerate(TARGETS):
                row[label + "_prediction_" + k] = float(pred[i, j])
                row[label + "_spread_" + k] = float(spread[i, j])
            row["observed_penalty"] = decisions[i]["realized_joint_penalty"]
            row[label + "_predicted_penalty"] = decisions[i]["both_with_spread"]
            row[label + "_selected"] = decisions[i]["selected_low_both_with_spread"]
    out.mkdir(parents=True, exist_ok=False)
    with (out / "predictions.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (out / "holdout.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    opt = cli.parse_args()
    if opt.out.exists() or opt.out.resolve().is_relative_to(ROOT / "data"):
        cli.error("Use a new folder outside data/")
    torch.set_num_threads(1)
    result = run(ROOT, opt.out)
    for model in ("original", "refit"):
        print(model, {key: result[model][key]["r2"] for key in TARGETS})
