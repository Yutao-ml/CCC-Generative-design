"""Check the relative axial compression of a complete, single-condition export.

Input displacements are signed face means in the same global coordinate system.
The loaded end lies at positive x. The pressure is a positive magnitude.
"""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ("record_id", "pressure_Pa", "length_um", "support_id",
           "loaded_ux_um", "opposite_ux_um")


def evaluate(rows, expected):
    by_id = {}
    cases = set()
    for row in rows:
        name = row["record_id"]
        if name in by_id or name not in expected:
            raise ValueError(f"Duplicate or unknown ID {name}")
        pressure, length, a, b = [float(row[k]) for k in
                                  ("pressure_Pa", "length_um", "loaded_ux_um", "opposite_ux_um")]
        support = row["support_id"].strip()
        if not all(map(math.isfinite, [pressure, length, a, b])) or min(pressure, length) <= 0 or not support:
            raise ValueError(f"Missing or invalid input for {name}")
        cases.add((pressure, length, support))
        shortening = b - a
        if shortening <= 0:
            raise ValueError(f"Check sign or loading direction for {name}")
        strain = shortening / length
        modulus = pressure * 1e-9 / strain
        if not math.isfinite(modulus) or modulus <= 0:
            raise ValueError(f"Invalid derived modulus for {name}")
        by_id[name] = dict(record_id=name, shortening_um=shortening,
                           apparent_compressive_strain=strain, apparent_modulus_GPa=modulus)
    if set(by_id) != set(expected) or len(cases) != 1:
        raise ValueError("Supply all IDs at one pressure, length and support condition")
    pressure, length, support = cases.pop()
    cm = [k for k, v in expected.items() if v == "modulus_reference"]
    if len(cm) != 1:
        raise ValueError("One modulus reference is required")
    benchmark = by_id[cm[0]]["apparent_modulus_GPa"]
    values = [by_id[k] for k in expected if expected[k] == "candidate"]
    summary = dict(pressure_Pa=pressure, length_um=length, support_id=support,
                   nominal_pressure_and_length_match=(pressure == 1e6 and length == 60.0),
                   reference_GPa=benchmark, candidates=len(values),
                   modulus_pass=sum(x["apparent_modulus_GPa"] >= benchmark for x in values),
                   scope="Separate face-pair calculation. Check boundary conditions and material model before comparison.")
    return [by_id[k] for k in expected], summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    out = args.out.resolve()
    if out.exists() or out.is_relative_to(ROOT / "data"):
        cli.error("Choose a new output directory outside data/")
    with (ROOT / "data/responses/mechanical_response.csv").open(encoding="utf-8-sig", newline="") as fp:
        expected = {r["record_id"]: r["role"] for r in csv.DictReader(fp)}
    with args.input.open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            cli.error("Expected " + ",".join(COLUMNS))
        table, summary = evaluate(reader, expected)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "relative_compression.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    (out / "case.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
