"""Check the two-face compression calculation and the four ET criteria.

The default command checks the distributed outputs without changing any file.
Use --out NEW_DIRECTORY for an independent copy of the derived tables.
"""
from pathlib import Path
import argparse
import csv
import io
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dmegan_examples.analysis import (ELECTROTHERMAL_KEYS, check_structure_response_table,
                                      read_csv, response_endpoints)

ET, CM = "ET_selected", "CM_selected"
KEYS = ("Jmean", "Jmax", "range_integral", "rise_integral")
CASES = {"original": ("original_support_faces.csv", "rigid_motion_suppression"),
         "fixed": ("fixed_faces.csv", "fixed_x0")}


def face_values(row, support):
    """Positive shortening is displacement at x=0 minus displacement at x=L."""
    p, length, a, b = (float(row[k]) for k in
                       ("pressure_Pa", "length_um", "loaded_ux_um", "opposite_ux_um"))
    if (row["support_id"] != support or p != 1e6 or length != 60.0
            or not all(map(math.isfinite, [a, b])) or (support == "fixed_x0" and b != 0)):
        raise ValueError(f"Inconsistent loading or support for {row['record_id']}")
    d = b - a
    if not math.isfinite(d):
        raise ValueError("Nonfinite face difference")
    apparent = p * 1e-9 * length / abs(d) if d else None
    if apparent is not None and not math.isfinite(apparent):
        raise ValueError("Nonfinite modulus")
    return dict(shortening_um=d, signed_compression_strain=d / length,
                eq19_GPa=apparent, sign_status="shortening" if d > 0 else
                "extension" if d < 0 else "zero")


def load_faces(data, kind, old):
    filename, support = CASES[kind]
    table = read_csv(data / "validation" / filename)
    if len(table) != len(old) or {r["record_id"] for r in table} != set(old):
        raise ValueError(f"Duplicate, missing or unmatched ID in {filename}")
    values = {}
    for row in table:
        key = row["record_id"]
        if kind == "original" and not math.isclose(abs(float(row["loaded_ux_um"])),
                float(old[key]["displacement_um"]), rel_tol=0., abs_tol=1.1e-8):
            raise ValueError(f"Loaded-face displacement mismatch for {key}")
        values[key] = face_values(row, support)
    if values[CM]["shortening_um"] <= 0:
        raise ValueError("The CM reference must shorten")
    return values


def rank(values, descending=True):
    """Competition ranks among candidates only. Ties receive the same rank."""
    ordered = sorted(values.values(), reverse=descending)
    mapping = {}
    for i, value in enumerate(ordered, 1):
        mapping.setdefault(value, i)
    return {k: mapping[v] for k, v in values.items()}


def bounds(group, field):
    n = sum(r[field] == "pass" for r in group)
    held = sum(r[field] == "review" for r in group)
    return [n, n + held]


def compute(root=ROOT):
    data = root / "data"
    cfg = json.loads((root / "configs/response_parameters.json").read_text("utf8"))
    p = cfg["compression"]
    if p["pressure_Pa"] != 1e6 or p["loading_length_m"] != 60e-6:
        raise ValueError("Unexpected pressure or gauge length")
    high = max(cfg["material_inputs_SI"]["Young_modulus_Pa"]) * 1e-9
    raw = response_endpoints(data)
    check_structure_response_table(data, raw)
    endpoints = {r["record_id"]: r for r in raw}
    if (endpoints[ET]["role"] != "electrothermal_reference" or
            endpoints[CM]["role"] != "modulus_reference"):
        raise ValueError("Incorrect ET or CM reference")
    old = {r["record_id"]: r for r in read_csv(data / "responses/mechanical_response.csv")}
    groups = {r["run_id"]: r["sampling_method"] for r in
              read_csv(data / "responses/structure_response.csv")}
    faces = {kind: load_faces(data, kind, old) for kind in CASES}
    limits = dict(zip(KEYS, (endpoints[ET][k] for k in ELECTROTHERMAL_KEYS), strict=True))
    if min(limits.values()) <= 0:
        raise ValueError("ET benchmarks must be positive")
    old_cm = endpoints[CM]["compressive_modulus_GPa"]
    rows = []
    for key, r in endpoints.items():
        ratios = {s: r[k] / limits[s] for s, k in zip(KEYS, ELECTROTHERMAL_KEYS, strict=True)}
        worst = max(ratios.values())
        old_e = r["compressive_modulus_GPa"]
        row = dict(record_id=key, role=r["role"], cohort=groups.get(key, "reference"),
                   **{f"ratio_{s}": v for s, v in ratios.items()}, R_ET=worst,
                   ET_pass=int(worst <= 1), historical_GPa=old_e,
                   historical_pass=int(old_e >= old_cm))
        for kind, table in faces.items():
            x = table[key]
            modulus = x["eq19_GPa"]
            ratio = modulus / table[CM]["eq19_GPa"] if modulus is not None else None
            above = modulus is not None and modulus > high
            state = ("review" if x["shortening_um"] <= 0 else
                     "pass" if ratio >= 1 else "fail")
            fields = dict(**x, R_E=ratio, eq19_pass=int(ratio >= 1) if ratio is not None else None,
                          above_phase_young=int(above), sign_screen=state,
                          extended_screen="review" if above else state,
                          joint_sign_screen=state if worst <= 1 else "fail")
            row.update({f"{kind}_{k}": v for k, v in fields.items()})
        rows.append(row)
    candidates = [r for r in rows if r["role"] == "candidate"]
    for key in ("R_ET", "historical_GPa", "original_eq19_GPa", "fixed_eq19_GPa"):
        ranks = rank({r["record_id"]: r[key] for r in candidates if r[key] is not None},
                     descending=key != "R_ET")
        for r in rows:
            r[f"rank_{key}"] = ranks.get(r["record_id"])
    scenarios = []
    for drop in [None, *KEYS]:
        selected = [r for r in candidates if all(r[f"ratio_{s}"] <= 1 for s in KEYS if s != drop)]
        scenarios.append(dict(
            omitted=drop or "none", ET_pass=len(selected),
            joint_historical=sum(r["historical_pass"] for r in selected),
            joint_original_eq19=sum(r["original_eq19_pass"] == 1 for r in selected),
            joint_original_sign_bounds=bounds(selected, "original_sign_screen"),
            joint_original_extended_bounds=bounds(selected, "original_extended_screen"),
            joint_fixed_sign_bounds=bounds(selected, "fixed_sign_screen")))
    summary = dict(candidates=len(candidates), pressure_Pa=p["pressure_Pa"], length_um=60,
                   highest_phase_Young_GPa=high, ET_thresholds=limits,
                   individual_ET_counts={s: sum(r[f"ratio_{s}"] <= 1 for r in candidates)
                                         for s in KEYS},
                   historical=dict(CM_GPa=old_cm,
                                   passes=sum(r["historical_pass"] for r in candidates)),
                   sensitivity=scenarios)
    for kind, table in faces.items():
        summary[kind] = dict(
            support_id=CASES[kind][1], CM_GPa=table[CM]["eq19_GPa"], ET_GPa=table[ET]["eq19_GPa"],
            eq19_passes=sum(r[f"{kind}_eq19_pass"] == 1 for r in candidates),
            sign_admissible=sum(r[f"{kind}_sign_status"] == "shortening" for r in candidates),
            nonshortening=[r["record_id"] for r in candidates if r[f"{kind}_sign_status"] != "shortening"],
            above_phase_young=[r["record_id"] for r in candidates if r[f"{kind}_above_phase_young"]],
            sign_bounds=bounds(candidates, f"{kind}_sign_screen"),
            extended_bounds=bounds(candidates, f"{kind}_extended_screen"),
            historical_changes_among_shortening=sum(
                r["historical_pass"] != r[f"{kind}_eq19_pass"] for r in candidates
                if r[f"{kind}_sign_status"] == "shortening"),
            max_abs_strain=max(abs(r[f"{kind}_signed_compression_strain"]) for r in candidates))
    return rows, summary


def results():
    rows, summary = compute()
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return {"face_screen.csv": buf.getvalue(),
            "summary.json": json.dumps(summary, indent=2, allow_nan=False) + "\n"}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="Write to a new directory instead of checking")
    args = cli.parse_args()
    outputs = results()
    if args.out:
        out = args.out.resolve()
        if out.is_relative_to((ROOT / "data").resolve()):
            cli.error("Use a new directory outside data/")
        out.mkdir(parents=True, exist_ok=False)
        for name, content in outputs.items():
            (out / name).write_text(content, encoding="utf8", newline="\n")
        print(f"Wrote {out}")
    else:
        for name, content in outputs.items():
            if (ROOT / "data/relative" / name).read_text("utf8") != content:
                raise ValueError(f"Derived values differ in {name}")
        print("PASS: both face exports and ET thresholds match the archived reanalysis.")
    s = json.loads(outputs["summary.json"])
    print(f"Original support: {s['original']['eq19_passes']} magnitude passes. "
          f"Sign-conditional pass bounds {s['original']['sign_bounds']}. "
          f"Fixed support: {s['fixed']['sign_bounds']}. "
          f"Joint pass bounds: {s['sensitivity'][0]['joint_original_sign_bounds']}.")


if __name__ == "__main__":
    main()
