"""Check the three axial load cases using exported face means and global reactions."""
import argparse
import csv
import hashlib
import json
import math
from statistics import median
from pathlib import Path

from relative_screen import compute, ET, CM, KEYS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FOLDER = DATA / "balance"
MODES = ("legacy", "fixed", "balanced")
TOL = 1e-6
GEO = dict(x0_um=0, xL_um=60, y0_um=30, z0_um=10, yL_um=30, zL_um=10,
           A0_um2=1200, AL_um2=1200, V_um3=72000)
COLUMNS = [*GEO, "pressure_Pa", "u0_um", "uL_um", "Rx_N", "Ry_N", "Rz_N",
           "Mx_Nm", "My_Nm", "Mz_Nm", "U_J", "peak_ratio"]


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def mechanics(row):
    """Use the signed applied traction at each face, SI units and moments about zero."""
    tag = row["condition"]
    if tag not in MODES:
        raise ValueError("Unknown boundary condition")
    a = {k: float(row[k]) for k in COLUMNS}
    if not all(map(math.isfinite, a.values())):
        raise ValueError("Nonfinite solver result")
    if any(not math.isclose(a[k], v, rel_tol=1e-9, abs_tol=1e-10) for k, v in GEO.items()):
        raise ValueError("Unexpected face centroid, area or volume")
    if a["U_J"] <= 0 or a["pressure_Pa"] != 1e6 or a["peak_ratio"] < 0:
        raise ValueError("Invalid load, energy or local diagnostic")
    if tag == "fixed" and abs(a["u0_um"]) > 1e-12:
        raise ValueError("The fixed face moved")
    L = a["xL_um"] - a["x0_um"]
    d = a["u0_um"] - a["uL_um"]
    if tag != "legacy" and d <= 0:
        raise ValueError("Positive shortening required for the two supported screens")
    loads = {"L": -a["pressure_Pa"] * a["AL_um2"] * 1e-12,
             "0": a["pressure_Pa"] * a["A0_um2"] * 1e-12 if tag == "balanced" else 0.0}
    force = abs(loads["L"])
    # For an axial force r cross F = (0, z Fx, -y Fx).
    applied_my = sum(a["z" + t + "_um"] * 1e-6 * f for t, f in loads.items())
    applied_mz = -sum(a["y" + t + "_um"] * 1e-6 * f for t, f in loads.items())
    rf = math.hypot(a["Rx_N"] + sum(loads.values()), a["Ry_N"], a["Rz_N"]) / force
    rm = math.hypot(a["Mx_Nm"], a["My_Nm"] + applied_my, a["Mz_Nm"] + applied_mz) / (force * L * 1e-6)
    # Work for a linearly ramped load depends on motion only at loaded faces.
    work = 0.5 * sum(f * a["u" + t + "_um"] * 1e-6 for t, f in loads.items())
    if work <= 0:
        raise ValueError("Nonpositive external work")
    rw = abs(a["U_J"] - work) / work
    if max(rf, rm, rw) > TOL:
        raise ValueError(f"Check equilibrium or work for {row['record_id']} / {tag}: {rf}, {rm}, {rw}")
    return dict(record_id=row["record_id"], condition=tag, shortening_um=d,
                force_residual=rf, moment_residual=rm, work_residual=rw,
                external_work_J=work, peak_vm_over_E=a["peak_ratio"],
                relative_strain=d/L,
                apparent_GPa=None if tag == "legacy" else a["pressure_Pa"] * 1e-9 * L / d)


def evaluate():
    faces, old = compute()
    faces = {r["record_id"]: r for r in faces}
    spec = json.loads((FOLDER / "run.json").read_text("utf8"))
    boundary = json.loads((DATA / "relative/boundary_extracts.json").read_text("utf8"))
    if (spec["template_sha256"] != boundary["template_sha256"] or
            spec["driver_sha256"] != hashlib.sha256((ROOT / "scripts/FaceBalance.java").read_bytes()).hexdigest()):
        raise ValueError("Source or model identity changed")
    if (spec["pressure_Pa"] != 1e6 or spec["mesh"] != [12, 12, 3] or
            spec["moment_origin_um"] != [0, 0, 0] or spec["ordered_assemblies"] != 302 or
            spec["input_count"] != 1208 or spec["linear_static"] is not True):
        raise ValueError("Unexpected run settings")
    for tag in MODES:
        case = dict(pressure_faces=[1, 6] if tag == "balanced" else [6],
                    fixed_faces=[1] if tag == "fixed" else [],
                    rigid_motion_suppression=tag != "fixed")
        if spec[tag] != case:
            raise ValueError("Unknown mechanical support or pressure face")
    sections = {(r["run_id"], int(r["section"])): r["source_sha256"]
                for r in read("agent/section_sources.csv")}
    for key, hashes in boundary["reference_section_sha256"].items():
        sections.update({(key, i+1): h for i, h in enumerate(hashes)})
    if len(sections) != 1208 or len(faces) != 302:
        raise ValueError("Incomplete source index")
    focus = {ET, CM, "SYS_100", "SRS_015", "STR_004"} | set(old["original"]["nonshortening"])
    expected = {(k, t) for k in faces for t in MODES if t == "balanced" or k in focus}
    prior = {t: {r["record_id"]: r for r in read("validation/" + fn)}
             for t, fn in [("legacy", "original_support_faces.csv"), ("fixed", "fixed_faces.csv")]}
    raw, checked = {}, {}
    for r in read("balance/solver_rows.csv"):
        k, t = r["record_id"], r["condition"]
        if (k, t) not in expected or (k, t) in raw:
            raise ValueError("Unexpected or duplicate solve")
        digest = hashlib.sha256("".join(sections[k, j] for j in range(1, 5)).encode("ascii"))
        if digest.hexdigest() != r["section_key"]:
            raise ValueError("Mismatch in section identity or order")
        if t in prior:
            for field, prev in [("u0_um", "opposite_ux_um"), ("uL_um", "loaded_ux_um")]:
                if not math.isclose(float(r[field]), float(prior[t][k][prev]), rel_tol=1e-7, abs_tol=1e-10):
                    raise ValueError("One-face solve differs from the earlier face exports")
        raw[k, t], checked[k, t] = r, mechanics(r)
    if set(raw) != expected or len(focus) != 40:
        raise ValueError("Incomplete solve set")
    report = {}
    for t in MODES:
        a = [v for (k, mode), v in checked.items() if mode == t]
        report[t] = dict(n=len(a), shortening=sum(v["shortening_um"] > 0 for v in a),
                         maxima={key: max(v[key] for v in a) for key in
                                 ("force_residual", "moment_residual", "work_residual", "peak_vm_over_E")})
    # The old and opposed loads share the same rigid-mode gauge. Virtual work
    # reciprocity relates opposite-load motion at x=L to the old relative motion.
    ref = checked[CM, "balanced"]["apparent_GPa"]
    table = []
    for k, row in faces.items():
        b = checked[k, "balanced"]
        cross = abs(float(raw[k, "balanced"]["uL_um"]) + row["original_shortening_um"])
        err = cross / b["shortening_um"]
        if err > TOL:
            raise ValueError(f"Cross-work mismatch for {k}")
        fixed = row["fixed_sign_screen"] == "pass"
        passed = b["apparent_GPa"] >= ref
        state = ("both" if passed else "fixed_only") if fixed else ("opposed_only" if passed else "neither")
        table.append(dict(record_id=k, role=row["role"], cohort=row["cohort"],
                          old_relative_um=row["original_shortening_um"],
                          old_extension=int(row["original_shortening_um"] < 0),
                          fixed_GPa=row["fixed_eq19_GPa"], opposed_GPa=b["apparent_GPa"],
                          opposed_shortening_um=b["shortening_um"], cross_work_residual=err,
                          fixed_R_E=row["fixed_R_E"], opposed_R_E=b["apparent_GPa"]/ref,
                          fixed_pass=int(fixed), opposed_pass=int(passed), comparison=state,
                          R_ET=row["R_ET"], joint_fixed=int(fixed and row["ET_pass"]),
                          joint_opposed=int(passed and row["ET_pass"])))
    c = [r for r in table if r["role"] == "candidate"]
    if len(c) != 300:
        raise ValueError("Reference separation failed")
    fixed_examples = [r for r in read("relative/fixed_loads.csv") if int(r["pressure_Pa"]) == 1000000]
    if len(fixed_examples) != 302 or {r["record_id"] for r in fixed_examples} != set(faces):
        raise ValueError("Unexpected fixed-case coverage")
    for r in fixed_examples:
        k = r["record_id"]
        if (k, "fixed") in raw:
            if not math.isclose(float(raw[k, "fixed"]["peak_ratio"]), float(r["peak_vm_over_E"]),
                                rel_tol=1e-6, abs_tol=1e-9):
                raise ValueError("Local fixed-support diagnostic differs from prior run")
    diagnostic = []
    for drop in [None, *KEYS]:
        selected = [v for v in c if all(faces[v["record_id"]]["ratio_" + j] <= 1
                                      for j in KEYS if j != drop)]
        diagnostic.append(dict(omitted=drop or "none", ET_passes=len(selected),
                               fixed_joint=sum(v["fixed_pass"] for v in selected),
                               opposed_joint=sum(v["opposed_pass"] for v in selected)))
    summary = dict(check_tolerance=TOL, equilibrium=report, candidates=len(c),
                   fixed_CM_GPa=old["fixed"]["CM_GPa"], opposed_CM_GPa=ref,
                   fixed_ET_GPa=old["fixed"]["ET_GPa"], opposed_ET_GPa=checked[ET, "balanced"]["apparent_GPa"],
                   fixed_passes=sum(v["fixed_pass"] for v in c), opposed_passes=sum(v["opposed_pass"] for v in c),
                   paired_counts={s:sum(v["comparison"]==s for v in c)
                                  for s in ("both", "fixed_only", "opposed_only", "neither")},
                   historical_extensions=sum(v["old_extension"] for v in c),
                   maximum_cross_work_residual=max(r["cross_work_residual"] for r in table),
                   individual_ET_counts=old["individual_ET_counts"], sensitivity=diagnostic)
    ratios = {r["record_id"]: r["fixed_GPa"] / r["opposed_GPa"] for r in c}
    summary["fixed_over_opposed"] = dict(
        median=median(ratios.values()), minimum=min(ratios.values()),
        maximum=max(ratios.values()), largest_case=max(ratios, key=ratios.get),
        at_least_2=sorted(k for k, v in ratios.items() if v >= 2),
        at_least_10=sorted(k for k, v in ratios.items() if v >= 10))
    # Vary the decision threshold only. No stiffness or FE signal is changed.
    summary["threshold_sensitivity"] = []
    for ratio in (0.95, 0.99, 1.0, 1.01, 1.05):
        a = {r["record_id"] for r in c if r["fixed_R_E"] >= ratio}
        b = {r["record_id"] for r in c if r["opposed_R_E"] >= ratio}
        summary["threshold_sensitivity"].append(dict(
            fraction_of_CM=ratio, fixed=len(a), opposed=len(b), both=len(a & b),
            different=len(a ^ b)))
    return list(checked.values()), table, summary


def export(folder, rows, table, summary):
    for name, values in [("residuals.csv", rows), ("supported_screen.csv", table)]:
        with (folder / name).open("x", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=values[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(values)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf8", newline="\n")


def same(a, b):
    if isinstance(b, dict):
        return isinstance(a, dict) and a.keys() == b.keys() and all(same(a[k], v) for k, v in b.items())
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(b, float):
        return math.isclose(float(a), b, rel_tol=1e-9, abs_tol=1e-14)
    return str(a) == ("" if b is None else str(b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write recalculated tables to a fresh directory outside data/")
    out = parser.parse_args().out
    result = evaluate()
    if out is None:
        for actual, computed in zip([read("balance/residuals.csv"), read("balance/supported_screen.csv"),
                                     json.loads((FOLDER / "summary.json").read_text("utf8"))], result):
            if not same(actual, computed):
                raise ValueError("Stored report differs from recomputed results")
    else:
        if out.resolve().is_relative_to(DATA):
            parser.error("Use a directory outside data/")
        out.mkdir(parents=True, exist_ok=False)
        export(out, *result)
    print(json.dumps(result[-1], indent=2))


if __name__ == "__main__":
    main()
