"""Recalculate screening counts and threshold sensitivity from the archived records."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dmegan_examples.analysis import (
    ELECTROTHERMAL_KEYS, check_structure_response_table, classify_responses,
    read_csv, response_endpoints, mechanical_subset, REVIEW_LIMIT,
)


def counts(et, cm):
    return {
        "records": int(len(et)), "electrothermal": int(et.sum()), "modulus": int(cm.sum()),
        "both": int((et & cm).sum()), "modulus_only": int((~et & cm).sum()),
        "electrothermal_only": int((et & ~cm).sum()), "neither": int((~et & ~cm).sum()),
    }


def calculate(root):
    data = root / "data"
    records = response_endpoints(data)
    check_structure_response_table(data, records)
    quality = classify_responses(records)
    rows = classify_responses(records, historical=True)
    subset = mechanical_subset(data, quality)
    ref = next(r for r in rows if r["role"] == "electrothermal_reference")
    cm_ref = next(r for r in rows if r["role"] == "modulus_reference")
    entries = [r for r in rows if r["role"] == "candidate"]
    names = [r["record_id"] for r in entries]
    cohort = {r["run_id"]: r["sampling_method"] for r in read_csv(data / "responses/structure_response.csv")}
    groups = np.array([cohort[name] for name in names])
    if len(set(groups)) != 3 or any((groups == g).sum() != 100 for g in set(groups)):
        raise ValueError("Unexpected cohort composition")
    fields = list(ELECTROTHERMAL_KEYS)
    matrix = np.array([[r[key] for key in fields] for r in entries])
    limits = np.array([ref[key] for key in fields])
    ratios = matrix / limits
    passed = ratios <= 1
    et = passed.all(axis=1)
    modulus = np.array([r["compressive_modulus_GPa"] for r in entries])
    cm = modulus >= cm_ref["compressive_modulus_GPa"]
    flagged = np.array([r["displacement_to_length_ratio"] > REVIEW_LIMIT for r in entries])
    peak = np.array([r["current_review"] == "upper_log_outlier" for r in entries])
    classification = counts(et, cm)
    if {v["record_id"] for v in subset} != {k for k, f in zip(names, flagged) if not f}:
        raise ValueError("Mechanical eligibility check failed")
    if any(bool(r["meets_both_conditions"]) != bool(b) for r, b in zip(entries, et & cm)):
        raise ValueError("Independent endpoint decisions disagree with the screening table")
    report = {
        "scope": ("Historical replay of all 300 entries except where post_hoc is specified. "
                  "See audit_evidence.py for signed re-extraction and the separate supported compression case."),
        "post_hoc": {
            "review_rule": "Hold mechanics if abs(displacement_um) / 60 exceeds 0.10",
            "electrothermal_records": len(entries),
            "mechanics_pending": int(flagged.sum()),
            "mechanical_subset": counts(et[~flagged], cm[~flagged]),
            "by_sampling_method": {
                g: counts(et[(groups == g) & ~flagged], cm[(groups == g) & ~flagged])
                for g in sorted(set(groups))},
        },
        "peak_above_800_A_cm2": {k: float(j) for k, j in zip(names, matrix[:, 1]) if j > 800.0},
        "minimum_range_integral_to_ET": float(ratios[:, 2].min()),
        "peak_and_peak_heating_below_ET": int((ratios[:, [1, 3]] < 1).all(axis=1).sum()),
        "criteria": dict(zip(fields, map(float, limits))),
        "modulus_threshold_GPa": cm_ref["compressive_modulus_GPa"],
        "all_four": classification,
        "by_sampling_method": {g: counts(et[groups == g], cm[groups == g]) for g in sorted(set(groups))},
        "individual_pass_counts": {k: int(passed[:, j].sum()) for j, k in enumerate(fields)},
        "largest_ratio_count_including_ties": {
            k: int((ratios[:, j] == ratios.max(axis=1)).sum()) for j, k in enumerate(fields)},
        "endpoint_minima": dict(zip(fields, map(float, matrix.min(axis=0)))),
        "leave_one_criterion_out_sensitivity": {
            k: counts(np.delete(passed, j, axis=1).all(axis=1), cm) for j, k in enumerate(fields)},
        "common_relative_relaxation_sensitivity": {
            str(f): counts((ratios <= 1 + f).all(axis=1), cm) for f in (0.05, 0.1, 0.2)},
        "modulus_condition_unresolved": {
            "joint_count_lower_bound": 0, "joint_count_upper_bound": int(et.sum()),
            "assumption": "All electrothermal values fixed. Every mechanical classification may change."},
        "historical_counts_for_pending_records": counts(et[flagged], cm[flagged]),
        "high_current_review_ids": [k for k, f in zip(names, peak) if f],
        "joint_upper_bound_if_flagged_currents_and_all_moduli_are_unknown":
            int((et | (peak & passed[:, [0, 2, 3]].all(axis=1))).sum()),
        "Jmax_and_peak_heating_integral_only": counts(passed[:, 1] & passed[:, 3], cm),
    }
    results = []
    for i, row in enumerate(entries):
        detail = dict(record_id=names[i], sampling_method=groups[i],
                      post_hoc_mechanics_included=not bool(flagged[i]))
        for j, name in enumerate(fields):
            detail[name] = float(matrix[i, j])
            detail["ratio_" + name] = ratios[i, j]
            detail["pass_" + name] = bool(passed[i, j])
        detail.update(limiting_endpoints="|".join(k for k, value in zip(fields, ratios[i])
                                                if value == ratios[i].max()),
                      pass_all_four=bool(et[i]), archived_modulus_pass=bool(cm[i]),
                      archived_joint_pass=bool(et[i] and cm[i]),
                      displacement_review=row["displacement_review"], current_review=row["current_review"])
        results.append(detail)
    return report, results


def render_full_range(rows, et, path):
    """Two rank plots. Each marker represents one retained candidate."""
    import math
    from html import escape
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 462" width="1060" height="462">',
                '<rect width="1060" height="462" fill="white"/>',
                '<g font-family="Arial, sans-serif" fill="#163048">',
                '<text x="40" y="34" font-size="21" font-weight="bold">All 300 screening responses</text>']
    colors = {"simple_random": "#24799D", "stratified_random": "#AB3B64", "systematic": "#5F53A0"}
    for x, key in zip((42, 220, 406), colors):
        elements.append(f'<text x="{x}" y="62" fill="{colors[key]}" font-size="14">{key.replace("_", " ").title()}</text>')
    elements.append('<text x="635" y="62" font-size="14" fill="#925100">Dashed line = ET benchmark</text>')
    panels = [(1, "Peak current density at 20 ms (A/cm²)", [50, 100, 200, 500, 1000, 2000, 4000]),
              (3, "Peak temperature-rise integral (K s)", [3, 5, 10, 20, 40])]
    for left, (col, title, ticks) in zip((93, 597), panels):
        key = ELECTROTHERMAL_KEYS[col]
        ordered = sorted(rows, key=lambda row: row[key])
        bottom, height, width = 377, 254, 412
        low, high = ticks[0], ticks[-1]
        def y(v):
            if not low <= v <= high:
                raise ValueError("Update the axis limits to include every observation")
            return bottom - height * math.log(v / low) / math.log(high / low)

        elements.append(f'<text x="{left}" y="99" font-size="16" font-weight="bold">{title}</text>')
        for t in ticks:
            h = y(t)
            elements.append(f'<path d="M{left} {h:.2f}h{width}" stroke="#D3DFE5"/>')
            elements.append(f'<text x="{left-10}" y="{h+5:.2f}" text-anchor="end" font-size="14">{t}</text>')
        elements.append(f'<path d="M{left} {y(et[key]):.2f}h{width}" stroke="#A45A00" stroke-dasharray="6 4" stroke-width="2"/>')
        for i, row in enumerate(ordered):
            x = left + width*i/(len(ordered)-1)
            v = row[key]
            color = colors[row["sampling_method"]]
            mark = escape(row["record_id"])
            elements.append(f'<circle cx="{x:.3f}" cy="{y(v):.3f}" r="2.3" fill="{color}"><title>{mark}  {v:.6g}</title></circle>')
        last = ordered[-1]
        elements.append(f'<text x="{left+width-9}" y="{y(last[key])+5:.2f}" text-anchor="end" font-size="14">{escape(last["record_id"])}  {last[key]:.2f}</text>')
        for i in [1, 100, 200, 300]:
            x = left + width*(i-1)/299
            elements.append(f'<text x="{x:.2f}" y="399" text-anchor="middle" font-size="13">{i}</text>')
    elements += ['<text x="42" y="441" font-size="14">Horizontal axis: ascending rank within each panel. Vertical axes: logarithmic. Hover over a point for its ID.</text>', '</g></svg>']
    path.write_text("\n".join(elements) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    if out.exists() or out.is_relative_to(ROOT / "data"):
        parser.error("Choose a new output directory outside data/")
    summary, rows = calculate(ROOT)
    out.mkdir(parents=True, exist_ok=False)
    render_full_range(rows, summary["criteria"], out / "full_range.svg")
    with (out / "criteria_by_entry.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "screening_audit.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                               encoding="utf-8")
    print(json.dumps({"historical": summary["all_four"], "post_hoc": summary["post_hoc"]}, indent=2))


if __name__ == "__main__":
    main()

