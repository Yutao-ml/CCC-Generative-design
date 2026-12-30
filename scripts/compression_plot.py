"""Check the released compression SVG or use --out NEW_FILE.svg to export it."""
import argparse
import csv
from html import escape
from math import isfinite, log
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/relative/face_screen.csv"
OUT = ROOT / "docs/compression_comparison.svg"
RATIOS = ("ratio_Jmean", "ratio_Jmax", "ratio_range_integral", "ratio_rise_integral")
HISTORY, ORIGINAL, FIXED = "historical_GPa", "original_eq19_GPa", "fixed_eq19_GPa"
INK, MUTED, GRID = "#132f43", "#40596c", "#d7e2e7"
PASS, FAIL, LIMIT = "#006d67", "#445a94", "#a3460e"


def read_screen(path):
    with path.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    candidates = [r for r in rows if r["role"] == "candidate"]
    refs = {r["role"]: r for r in rows if r["role"] != "candidate"}
    if (len(rows) != 302 or len(candidates) != 300 or len({r["record_id"] for r in rows}) != 302
            or {k: r["record_id"] for k, r in refs.items()} !=
            {"modulus_reference": "CM_selected", "electrothermal_reference": "ET_selected"}):
        raise ValueError("Expected 300 distinct candidates plus CM and ET")
    for row in rows:
        for key in (*RATIOS, "R_ET", HISTORY, ORIGINAL, FIXED, "original_shortening_um",
                    "fixed_shortening_um"):
            value = float(row[key])
            if not isfinite(value) or (value <= 0 and key != "original_shortening_um"):
                raise ValueError(f"Invalid {key} for {row['record_id']}")
            row[key] = value
        if row["R_ET"] != max(row[key] for key in RATIOS):
            raise ValueError(f"Inconsistent ET ratio for {row['record_id']}")
        if row["original_shortening_um"] == 0:
            raise ValueError("Zero displacement has no finite modulus")
    return candidates, refs["modulus_reference"], refs["electrothermal_reference"]


def comparisons(candidates, cm, et):
    """Recompute counts with each convention's own CM and the same four ET limits."""
    for support, rule, column, signed in (
        ("Original", "Loaded face only (historical)", HISTORY, False),
        ("Original", "Two faces, magnitude only", ORIGINAL, False),
        ("Original", "Two faces, shortening required", ORIGINAL, True),
        ("Fixed at x = 0", "Two faces, shortening required", FIXED, True),
    ):
        # All fixed-support records shorten, as checked by read_screen.
        eligible = [r for r in candidates if not signed or column == FIXED
                    or r["original_shortening_um"] > 0]
        passes = [r for r in eligible if r[column] >= cm[column]]
        yield (support, rule, f"{cm[column]:.3f}", f"{et[column]:.3f}", len(passes),
               len(eligible) - len(passes), len(candidates) - len(eligible),
               sum(r["R_ET"] <= 1 for r in passes))


def render(path=SOURCE):
    cases, cm, et = read_screen(path)
    table = list(comparisons(cases, cm, et))
    if any(r["R_ET"] <= 1 for r in cases):
        raise ValueError("The zero-pass ET interpretation requires a new caption")
    ordered = sorted(cases, key=lambda r: r[FIXED])
    limit = cm[FIXED]
    n_pass, n_fail = table[-1][4:6]
    pending = table[2][6]
    above = table[1][4] - table[2][4]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="844" viewBox="0 0 1160 844">',
        '<title>Compression screening and boundary sensitivity</title>',
        f'<desc>With the opposite face fixed, {n_pass} of {len(cases)} candidates reach '
        f'{limit:.3f} GPa. None meets all four electrothermal limits. Under the original '
        f'constraints, {pending} candidates extend and remain pending in the shortening check.</desc>',
        '<rect width="1160" height="844" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]
    put = svg.append

    def text(x, y, label, size=16, anchor="start", bold=False, color=INK):
        put(f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(label))}</text>')

    def line(x1, y1, x2, y2, color=GRID, dashed=False):
        style = ' stroke-width="2" stroke-dasharray="7 4"' if dashed else ''
        put(f'<path d="M{x1:.3f} {y1:.3f}L{x2:.3f} {y2:.3f}" stroke="{color}"{style}/>')

    text(32, 40, "Compression screening and boundary sensitivity", 29, bold=True)
    text(32, 70, f"Both plots fix the face at x = 0. All {len(cases)} candidates shorten at 1 MPa, "
         "but none meets all four electrothermal limits.", 18, color=MUTED)
    line(32, 88, 1128, 88)
    text(32, 121, "A    Apparent modulus distribution", 21, bold=True)
    text(608, 121, "B    Joint screening", 21, bold=True)
    line(955, 115, 990, 115, LIMIT, True)
    text(1000, 121, "Pass thresholds", 16, color=LIMIT)

    bottom, top, width = 450, 146, 470

    def y(value):
        if not 0 <= value <= 20:
            raise ValueError("Modulus outside plotted range")
        return bottom - value / 20 * (bottom - top)

    def ratio_x(ratio):
        if not 0.5 <= ratio <= 36:
            raise ValueError("ET ratio outside plotted range")
        return 656 + width * log(ratio / 0.5) / log(36 / 0.5)

    for left, panel in ((80, "distribution"), (656, "joint")):
        joint = panel == "joint"
        put(f'<g id="{panel}">')
        put(f'<rect x="{left}" y="{top}" width="{width}" height="{bottom-top}" fill="#f8fbfc"/>')
        if joint:
            put(f'<rect x="{left}" y="{top}" width="{ratio_x(1)-left:.3f}" '
                f'height="{y(limit)-top:.3f}" fill="#cdeee5"/>')
        for tick in range(0, 21, 5):
            line(left, y(tick), left + width, y(tick))
            text(left - 10, y(tick) + 5, tick, 15, "end", color=MUTED)
        put(f'<g transform="translate({left-49} 298) rotate(-90)">')
        text(0, 0, "Apparent modulus (GPa)", 17, "middle")
        put('</g>')

        def rank_x(rank):
            return left + (rank - 1) * width / (len(cases) - 1)

        ticks = (0.5, 1, 2, 4, 8, 16, 32) if joint else (1, 50, 100, 150, 200, 250, 300)
        for tick in ticks:
            x = ratio_x(tick) if joint else rank_x(tick)
            line(x, top, x, bottom)
            text(x, bottom + 23, tick, 15, "middle", color=MUTED)
        label = ("Largest of four ET ratios (log scale)" if joint
                 else "Candidate rank by increasing modulus")
        text(left + width / 2, 502, label, 17, "middle")
        line(left, bottom, left + width, bottom, MUTED)
        line(left, top, left, bottom, MUTED)
        line(left, y(limit), left + width, y(limit), LIMIT, True)
        if joint:
            line(ratio_x(1), top, ratio_x(1), bottom, LIMIT, True)
            center = (left + ratio_x(1)) / 2
            text(center, 169, "Joint", 15, "middle", True, PASS)
            text(center, 189, "0 pass", 15, "middle", True, PASS)
            text(center, 306, "ET ≤ 1", 15, "middle", True, LIMIT)
            text(1106, 326, "Lowest ET ratio", 16, "end", color=MUTED)
            text(1106, 355, f"{min(r['R_ET'] for r in cases):.3f}", 24, "end", True)
        else:
            text(92, y(limit) - 12, f"CM = {limit:.3f} GPa", 16, bold=True, color=LIMIT)
            text(294, 294, f"{n_pass} at or above CM", 20, bold=True, color=PASS)
            text(294, 322, f"{n_fail} below CM", 20, bold=True, color=FAIL)
            text(294, 353, f"{ordered[0][FIXED]:.3f}–{ordered[-1][FIXED]:.3f} GPa", 16, color=MUTED)
        for rank, row in enumerate(ordered, 1):
            value, ratio = row[FIXED], row["R_ET"]
            x = ratio_x(ratio) if joint else rank_x(rank)
            color = PASS if value >= limit else FAIL
            tooltip = f"{row['record_id']} · {value:.5g} GPa · maximum ET ratio {ratio:.5g}"
            put(f'<circle cx="{x:.3f}" cy="{y(value):.3f}" r="{3 if joint else 2.4}" '
                f'fill="{color}" fill-opacity="0.68"><title>{escape(tooltip)}</title></circle>')
        put('</g>')

    line(32, 522, 1128, 522)
    text(32, 556, "C    Displacement rules and support conditions", 21, bold=True)
    text(1128, 555, "Each row uses its own CM threshold.", 16, "end", color=MUTED)
    headings = ("Support", "Displacement rule", "CM (GPa)", "ET (GPa)", "Pass", "Fail", "Pending", "Joint pass")
    positions = (44, 212, 571, 687, 788, 870, 970, 1075)
    for i, row in enumerate((headings, *table)):
        baseline = 593 + 36 * i
        if i in (0, 4):
            color = "#e9f0f4" if i == 0 else "#e2f3ef"
            put(f'<rect x="32" y="{baseline-24}" width="1096" height="36" fill="{color}"/>')
        line(32, baseline + 12, 1128, baseline + 12)
        for j, (x, cell) in enumerate(zip(positions, row, strict=True)):
            highlight = i == 3 and j == 6
            text(x, baseline, cell, 16, "start" if j < 2 else "middle",
                 i in (0, 4) or highlight, LIMIT if highlight else INK)
    text(32, 776, f"Under the original constraints, {pending} candidates extend. "
         f"Of these, {above} reach CM by magnitude alone. All {pending} remain pending when shortening is required.", 15)
    text(32, 801, "The original support suppresses rigid motion. Fixing the opposite face changes "
         "the boundary condition. This comparison tests sensitivity only.", 15)
    text(32, 826, "CM and ET are reference assemblies, excluded from counts. A joint pass requires "
         "the modulus criterion and all four ET ratios ≤ 1.", 15, color=MUTED)
    put("</g></svg>")
    return "\n".join(svg) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write a new SVG file outside data/")
    target = parser.parse_args().out
    svg = render()
    if target:
        if target.resolve().is_relative_to((ROOT / "data").resolve()):
            parser.error("Choose an output outside data/")
        with target.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(svg)
        print(f"Wrote {target}")
    elif svg != OUT.read_text(encoding="utf8"):
        raise ValueError("The compression SVG differs from face_screen.csv")
    else:
        print("Verified both 300-candidate panels and the compression comparison.")


if __name__ == "__main__":
    main()
