"""Held-out diagnostics for the released 21-feature surrogate and tail rule."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dmegan_examples.agent_feedback import (
    FrozenRFFEnsemble, _read_numeric_csv, differentiable_volume_fingerprint, tail_size,
)
from dmegan_examples.analysis import read_csv, response_endpoints, check_structure_response_table

TARGETS = ("Jmax_20ms_A_cm2", "temperature_range_integral_K_s")


def load_data(root):
    data = root / "data"
    check_structure_response_table(data, response_endpoints(data))
    path = data / "agent/feedback_soft21.csv"
    keys = [r["run_id"] for r in read_csv(path)]
    x, y = _read_numeric_csv(path)
    methods = {r["run_id"]: r["sampling_method"] for r in read_csv(data / "responses/structure_response.csv")}
    fields, sources = {}, {}
    for part in sorted((data / "agent").glob("section_fields_*.npz")):
        with np.load(part, allow_pickle=False) as arrays:
            ids, images = arrays["run_ids"].tolist(), arrays["fields"]
            if images.shape != (len(ids), 4, 100, 100):
                raise ValueError("Unexpected section array shape")
            for i, key in enumerate(ids):
                if key in fields:
                    raise ValueError(f"Duplicate assembly {key}")
                fields[key] = images[i]
                sources[key] = (part.relative_to(root).as_posix(), i)
    if len(keys) != 300 or set(keys) != set(fields) or set(keys) != set(methods):
        raise ValueError("Candidate identities differ between tables")
    seen, hashes = set(), set()
    for row in read_csv(data / "agent/section_sources.csv"):
        key = row["run_id"]
        section = int(row["tensor_section_index"])
        if (key, section) in seen or section not in range(4) or int(row["section"]) != section + 1:
            raise ValueError(f"Invalid section index for {key}")
        if sources[key] != (row["npz_file"], int(row["index_in_file"])):
            raise ValueError(f"Unexpected section location for {key}")
        digest = row["source_sha256"]
        if len(digest) != 64 or digest in hashes:
            raise ValueError("Check source identifiers and group shared sections before validation")
        hashes.add(digest)
        seen.add((key, section))
    if len(seen) != 4 * len(keys):
        raise ValueError("Incomplete section provenance")
    images = np.stack([fields[key] for key in keys])
    if not np.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError("Expected finite normalized fields")
    fingerprints = {hashlib.sha256(t.astype("<f8", copy=False).tobytes()).digest()
                    for assembly in images for t in assembly}
    if len(fingerprints) != 4 * len(keys):
        raise ValueError("Duplicate arrays require grouped validation")
    with torch.no_grad():
        fields = torch.as_tensor(images, dtype=torch.float32).reshape(-1, 1, 100, 100)
        np.testing.assert_allclose(differentiable_volume_fingerprint(fields).numpy(), x, rtol=0, atol=1e-7)
    cohorts = np.array([methods[key] for key in keys])
    if len(set(cohorts)) != 3 or any(np.sum(cohorts == c) != 100 for c in set(cohorts)):
        raise ValueError("Expected three sampling cohorts of 100 entries")
    return keys, cohorts, x, y


def ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - 0.5 * (counts + 1))[inverse]


def rho(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def top(a, k):
    return set(np.argsort(-a, kind="stable")[:k])


def score(y, p, sd, ref, median):
    k = tail_size(len(y))
    err = np.abs(p-y)
    return dict(r2=float(1 - np.sum(err**2)/np.sum((y-y.mean())**2)),
                mae=float(err.mean()), rmse=float(np.sqrt(np.mean(err**2))),
                mean_baseline_mae=float(np.mean(np.abs(ref-y))),
                median_baseline_mae=float(np.mean(np.abs(median-y))),
                skill_vs_training_mean=float(1 - np.sum(err**2)/np.sum((ref-y)**2)),
                spearman=rho(y, p), largest_decile_recall=len(top(p, k) & top(y, k))/k,
                spread_absolute_error_spearman=rho(err, sd),
                nonpositive_predictions=int(np.sum(p <= 0)))


def fit(x, y, train, test, cfg, params=None):
    if np.intersect1d(train, test).size:
        raise ValueError("Training and test sets overlap")
    gamma, ridge = params or (cfg["physics_rff_gamma"], cfg["physics_ridge"])
    model = FrozenRFFEnsemble(x[train], y[train], members=cfg["physics_ensemble_members"],
                              features=cfg["physics_rff_features"], gamma=gamma, ridge=ridge,
                              seed=cfg["seed"] + 917)
    with torch.no_grad():
        mean, sd, _ = model(torch.tensor(x[test], dtype=torch.float32))
        out = mean.double().numpy(), sd.double().numpy()
    if not all(np.isfinite(a).all() for a in out):
        raise ArithmeticError("Non-finite prediction")
    return out


GRID = [(gamma, ridge) for gamma in (0.001, 0.003, 0.01, 0.03, 0.1, 0.35)
        for ridge in (0.01, 0.1, 0.5, 2.0)]


def select_parameters(x, y, train, cfg, seed):
    """Choose one shared RFF bandwidth and ridge weight using inner training data only."""
    if len(np.unique(train)) != len(train) or len(train) < 8:
        raise ValueError("Distinct training records are required")
    scales = np.array([cfg["physics_target_jmax"], cfg["physics_target_cum_delta_t"]])
    losses = np.zeros(len(GRID))
    for valid in np.array_split(np.random.default_rng(seed).permutation(train), 4):
        inner = np.setdiff1d(train, valid)
        for j, choice in enumerate(GRID):
            pred, _ = fit(x, y, inner, valid, cfg, choice)
            losses[j] += np.abs((pred-y[valid])/scales).sum()
    losses /= (2 * len(train))
    best = int(np.argmin(losses))
    return dict(gamma=GRID[best][0], ridge=GRID[best][1], inner_normalized_mae=float(losses[best]),
                inner_seed=seed, grid_normalized_mae=losses.tolist())


def tune(x, y, train, test, cfg, seed):
    if np.intersect1d(train, test).size:
        raise ValueError("Training and test sets overlap")
    choice = select_parameters(x, y, train, cfg, seed)
    pred, sd = fit(x, y, train, test, cfg, (choice["gamma"], choice["ridge"]))
    return pred, sd, choice


def tail_diagnostic(y, pred, sd, cfg, partitions, seed):
    # Compare held-out rankings with realized penalties. This is a post-study
    # diagnostic on archived records, with no generator updates.
    scales = np.array([cfg["physics_target_jmax"], cfg["physics_target_cum_delta_t"]])
    realized = np.logaddexp(0, y / scales - 1).mean(axis=1)
    predicted = np.logaddexp(0, (pred + cfg["physics_ucb_beta"] * sd) / scales - 1).mean(axis=1)
    rng = np.random.default_rng(seed)
    shuffled = [rng.permutation(fold) for fold in partitions]
    result = {}
    for n in (3, 10, 30, 60):
        k = tail_size(n, cfg["physics_cvar_alpha"])
        overlap, values, maxima, means = [], [], [], []
        for fold in shuffled:
            for block in fold.reshape(-1, n):
                a, b = predicted[block], realized[block]
                selection = top(a, k)
                overlap.append(len(selection & top(b, k)) / k)
                values.append(float(a[sorted(selection)].mean()))
                maxima.append(float(a.max()))
                means.append(float(a.mean()))
        result[str(n)] = dict(k=k, selected_fraction=k/n, batches=len(values),
                              mean_tail=float(np.mean(values)), mean_maximum=float(np.mean(maxima)),
                              mean_batch_average=float(np.mean(means)), mean_tail_overlap=float(np.mean(overlap)),
                              expected_random_overlap=k/n)
    return result


def held_out_decisions(y, pred, sd, cfg, folds, keys):
    """Compare fixed ranking rules at equal budgets within each test fold."""
    scales = np.array([cfg["physics_target_jmax"], cfg["physics_target_cum_delta_t"]])
    adjusted = pred + cfg["physics_ucb_beta"] * sd
    terms = np.logaddexp(0, adjusted / scales - 1)
    rules = {
        "both_with_spread": terms.mean(axis=1),
        "current_with_spread": terms[:, 0],
        "temperature_with_spread": terms[:, 1],
        "both_means_only": np.logaddexp(0, pred / scales - 1).mean(axis=1),
    }
    # Rank first. Only after selection use the archived outputs to assess decisions.
    kept = {name: np.zeros(len(keys), dtype=bool) for name in rules}
    high = {name: np.zeros(len(keys), dtype=bool) for name in rules}
    for test in folds:
        k = tail_size(len(test), cfg["physics_cvar_alpha"])
        for name, values in rules.items():
            kept[name][test[sorted(top(-values[test], k))]] = True
            high[name][test[sorted(top(values[test], k))]] = True
    penalty = np.logaddexp(0, y / scales - 1).mean(axis=1)
    per_fold = []
    for i, test in enumerate(folds):
        k = tail_size(len(test), cfg["physics_cvar_alpha"])
        best = top(-penalty[test], k)
        worst = top(penalty[test], k)
        item = {}
        for name, values in rules.items():
            selected = test[kept[name][test]]
            local_low = set(np.flatnonzero(kept[name][test]))
            local_high = set(np.flatnonzero(high[name][test]))
            item[name] = dict(
                selected_count=len(selected), expected_random_recall=k/len(test),
                lowest_decile_recall=len(best & local_low)/k,
                highest_decile_recall=len(worst & local_high)/k,
                selected_penalty_ratio=float(penalty[selected].mean()/penalty[test].mean()),
                selected_current_ratio=float(y[selected, 0].mean()/y[test, 0].mean()),
                selected_temperature_ratio=float(y[selected, 1].mean()/y[test, 1].mean()),
                rank_correlation=rho(penalty[test], values[test]),
            )
        per_fold.append(item)
    summary = {name: {k: float(np.mean([r[name][k] for r in per_fold]))
                      for k in per_fold[0][name] if all(r[name][k] is not None for r in per_fold)}
               for name in rules}
    detail = []
    for i, key in enumerate(keys):
        row = dict(run_id=key, realized_joint_penalty=float(penalty[i]))
        for name, values in rules.items():
            row[name] = float(values[i])
            row["selected_low_" + name] = bool(kept[name][i])
            row["selected_high_" + name] = bool(high[name][i])
        detail.append(row)
    return {"fold_mean": summary, "by_fold": per_fold}, detail


def peak_influence(keys, y, estimate, sd, folds):
    """Report peak sensitivity without refitting, clipping or changing any score."""
    index = int(np.argmax(y))
    test = next(block for block in folds if index in block)
    training = np.setdiff1d(np.arange(len(y)), test)
    residual_sq = (estimate-y)**2
    error = float(residual_sq.sum())
    other = np.arange(len(y)) != index
    return dict(run_id=keys[index], observed=float(y[index]),
                predicted=float(estimate[index]), member_sd=float(sd[index]),
                largest_training_response=float(y[training].max()),
                current_rank_within_test=int(1 + (estimate[test] > estimate[index]).sum()),
                test_count=int(len(test)),
                share_of_total_squared_error=float(residual_sq[index]/error) if error else 0.0,
                other_entries_mae_same_predictions=float(np.mean(np.abs(estimate[other]-y[other]))))


def average_dict(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]
            if all(k in r and r[k] is not None for r in rows)}


def evaluate(root, out, tuning=False, nested_repeats=False):
    keys, groups, x, y = load_data(root)
    cfg = json.loads((root / "configs/agent_training.json").read_text(encoding="utf-8"))["parameters"]
    indices = np.arange(len(keys))
    cohorts = [indices[groups == name] for name in sorted(set(groups))]
    protocols = []
    for seed in range(5):
        order = np.random.default_rng(seed).permutation(indices)
        protocols.append((f"repeat_{seed}", [np.sort(order[i::5]) for i in range(5)], False))
    if nested_repeats:
        protocols.extend([(f"nested_{label}", folds, True) for label, folds, _ in protocols])
    protocols.append(("held_out_cohorts", cohorts, False))
    if tuning:
        protocols.append(("exploratory_nested_cohorts", cohorts, True))
    report = {
        "scope": "Held-out diagnostics using retained numerical responses. No new training of the generator or field solves.",
        "columns": {"current_density": "A/cm^2", "temperature_range_integral": "K s",
                    "penalties": "dimensionless", "selection_budget": "10 percent per test fold"},
        "protocol_summary": {
            "repeat": "Five permutations with five outer folds each. Report metrics per repeat before averaging.",
            "cohort": "One sampling cohort held out at a time. Compute pooled errors and within-cohort selection.",
            "nested": "Exploratory only. Four inner folds per outer training set. No change to the default agent."
        },
        "assembly_count": len(keys), "source_sections_checked": 4 * len(keys),
        "members": cfg["physics_ensemble_members"], "features_per_member": cfg["physics_rff_features"],
        "default_assemblies": cfg["batch_size"] // cfg["physics_feedback_group_size"],
        "protocols": {},
    }
    if tuning or nested_repeats:
        report["grid_gamma_ridge"] = GRID
        report["tuning_criterion"] = "Mean absolute errors divided by 135 A/cm^2 and 0.85 K s, averaged over channels."
    rows = []
    for label, folds, nested in protocols:
        if not np.array_equal(np.sort(np.concatenate(folds)), indices):
            raise ValueError("Each assembly must be held out exactly once per protocol")
        estimate, spread, reference, medians = [np.empty_like(y, dtype=float) for _ in range(4)]
        assignment = np.zeros(len(keys), dtype=int)
        selected = {}
        for f, test in enumerate(folds):
            train = np.setdiff1d(indices, test)
            assignment[test] = f
            reference[test] = y[train].mean(axis=0)
            medians[test] = np.median(y[train], axis=0)
            if nested:
                pred, sd, choices = tune(x, y, train, test, cfg, 3000 + f)
                name = str(f) if "repeat_" in label else str(groups[test[0]])
                selected[name] = choices
            else:
                pred, sd = fit(x, y, train, test, cfg)
            estimate[test], spread[test] = pred, sd
        def metrics(idx):
            return {key: score(y[idx, j], estimate[idx, j], spread[idx, j], reference[idx, j], medians[idx, j])
                    for j, key in enumerate(TARGETS)}
        item = {"pooled": metrics(indices)}
        if "repeat_" in label:
            item["tail_diagnostics"] = tail_diagnostic(y, estimate, spread, cfg, folds, 7000 + int(label[-1]))
        else:
            item["by_held_out_cohort"] = {str(groups[test[0]]): metrics(test) for test in folds}
        if selected:
            item["inner_selections"] = selected
        item["current_peak_influence"] = peak_influence(keys, y[:, 0], estimate[:, 0], spread[:, 0], folds)
        item["held_out_selection"], decisions = held_out_decisions(y, estimate, spread, cfg, folds, keys)
        report["protocols"][label] = item
        for i, key in enumerate(keys):
            row = dict(protocol=label, fold=int(assignment[i]), run_id=key, sampling_method=groups[i])
            for j, name in enumerate(TARGETS):
                for data, prefix in ((y, "retained"), (estimate, "predicted"),
                                     (spread, "ensemble_sd"), (reference, "training_mean"),
                                     (medians, "training_median")):
                    row[f"{prefix}_{name}"] = data[i, j]
            row.update(decisions[i])
            rows.append(row)
    repeats = [report["protocols"][f"repeat_{i}"] for i in range(5)]
    report["tail_repeat_mean"] = {
        n: {k: float(np.mean([r["tail_diagnostics"][n][k] for r in repeats]))
            for k in repeats[0]["tail_diagnostics"][n]} for n in repeats[0]["tail_diagnostics"]}
    for prefix in (["", "nested_"] if nested_repeats else [""]):
        runs = [report["protocols"][f"{prefix}repeat_{i}"] for i in range(5)]
        report[prefix + "five_repeat_mean"] = {
            name: average_dict([run["pooled"][name] for run in runs]) for name in TARGETS}
        rules = [run["held_out_selection"]["fold_mean"] for run in runs]
        report[prefix + "selection_mean"] = {
            name: average_dict([r[name] for r in rules]) for name in rules[0]}
    out.mkdir(parents=True, exist_ok=False)
    if nested_repeats:
        report["nested_tail_repeat_mean"] = {
            n: average_dict([run["tail_diagnostics"][n] for run in runs])
            for n in runs[0]["tail_diagnostics"]}
        # Only the out-of-fold results above measure prediction performance.
        choice = select_parameters(x, y, indices, cfg, 3000)
        report["all_records_refit_choice"] = choice
        config = json.loads((root / "configs/agent_training.json").read_text(encoding="utf-8"))
        config["description"] = "Historical-library RFF hyperparameter refit on 300 records for new runs"
        config["parameters"].update(physics_rff_gamma=choice["gamma"], physics_ridge=choice["ridge"])
        (out / "refit_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")
    with (out / "held_out_predictions.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "surrogate_audit.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n",
                                             encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items()
                      if key.endswith("five_repeat_mean")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--nested", action="store_true",
                        help="Add a post-study four-fold inner selection using only the outer training cohorts")
    parser.add_argument("--nested-repeats", action="store_true",
                        help="Also run four-fold inner selection within each repeated outer training set")
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to((ROOT / "data").resolve()):
        parser.error("Choose a new output directory outside data/")
    torch.set_num_threads(1)
    evaluate(ROOT, args.out, args.nested, args.nested_repeats)

