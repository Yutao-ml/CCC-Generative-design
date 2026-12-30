"""Audit two fixed-support load levels from matched stationary solution exports."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "data"
LOW, HIGH = 100, 1_000_000


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def audit(records):
    source = json.loads((DATA / "relative/boundary_extracts.json").read_text("utf8"))
    for kind, active in (("fixed", "true"), ("original", "false")):
        lines = source[kind]["lines"]
        opposite = "false" if active == "true" else "true"
        if (f'feature("fix1").active({active})' not in lines["333"]
                or f'feature("rms_gen21").active({opposite})' not in lines["331"]
                or 'feature("roller_gen21").active(false)' not in lines["330"]):
            raise ValueError("Inconsistent support definition")
    src = read("agent/section_sources.csv")
    sections = {(r["run_id"], int(r["section"])): r["source_sha256"] for r in src}
    if len(sections) != 1200 or len(src) != 1200:
        raise ValueError("Expected four sections per candidate")
    for key, hashes in source["reference_section_sha256"].items():
        if len(hashes) != 4:
            raise ValueError("Missing reference section")
        for i, digest in enumerate(hashes, 1):
            sections[key, i] = digest
    faces = read("validation/fixed_faces.csv")
    fixed = {r["record_id"]: r for r in faces}
    values = {LOW: {}, HIGH: {}}
    if len(faces) != 302 or len(fixed) != 302 or len(sections) != 1208:
        raise ValueError("Incomplete assembly list")
    for row in records:
        k, p = row["record_id"], int(row["pressure_Pa"])
        if p not in values or k not in fixed or k in values[p]:
            raise ValueError("Unmatched record or duplicate pressure")
        block = "".join(sections[k, i] for i in range(1, 5)).encode("ascii")
        if hashlib.sha256(block).hexdigest() != row["section_key"]:
            raise ValueError(f"Section order mismatch for {k}")
        x, y, e, q = (float(row[s]) for s in
                      ("loaded_ux_um", "opposite_ux_um", "exported_GPa", "peak_vm_over_E"))
        if not all(map(math.isfinite, (x, y, e, q))) or x >= 0 or y != 0 or q <= 0:
            raise ValueError(f"Invalid fixed-face record {k}")
        if p == HIGH and (x != float(fixed[k]["loaded_ux_um"])
                          or y != float(fixed[k]["opposite_ux_um"])
                          or fixed[k]["support_id"] != "fixed_x0"
                          or p != float(fixed[k]["pressure_Pa"])
                          or float(fixed[k]["length_um"]) != 60):
            raise ValueError(f"High-pressure record differs from fixed_faces for {k}")
        apparent = p * 60e-9 / (y - x)
        if not math.isclose(apparent, e, rel_tol=1e-11):
            raise ValueError(f"Modulus or units inconsistent for {k}")
        values[p][k] = (apparent, q, y - x)
    a, b = values[LOW], values[HIGH]
    if set(a) != set(fixed) or set(b) != set(fixed):
        raise ValueError("Provide both pressures for every ID")
    cm = "CM_selected"
    candidates = set(a) - {cm, "ET_selected"}
    result = {}
    passed = []
    for p, t in values.items():
        passed.append({k for k in candidates if t[k][0] >= t[cm][0]})
        proxy = [item[1] for item in t.values()]
        result[str(p)] = dict(records=len(t), CM_GPa=t[cm][0], ET_GPa=t["ET_selected"][0],
                              candidate_passes=len(passed[-1]), proxy_above_one=sum(x > 1 for x in proxy),
                              proxy_min_median_max=[min(proxy), median(proxy), max(proxy)])
    result["changed_decisions"] = sorted(passed[0] ^ passed[1])
    result["max_relative_mismatch"] = {
        name: max(abs(b[k][i] / a[k][i] / factor - 1) for k in a)
        for i, (name, factor) in enumerate((("modulus", 1), ("proxy", HIGH / LOW),
                                           ("shortening", HIGH / LOW)))}
    return result


if __name__ == "__main__":
    print(json.dumps(audit(read("relative/fixed_loads.csv")), indent=2, allow_nan=False))
