"""Check the paired support SVG or export a copy with --out NEW_FILE.svg."""
import argparse
from collections import Counter
import csv
from html import escape
from math import floor, isfinite, log10
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/balance/supported_screen.csv"
OUT = ROOT / "docs/support_agreement.svg"
GROUPS = {
    "both": ("Pass both", "#00786d"),
    "fixed_only": ("Pass fixed face only", "#b64b08"),
    "opposed_only": ("Pass opposed pressure only", "#8c3687"),
    "neither": ("Pass neither", "#47689d"),
}


def render(path=SOURCE):
    with path.open(encoding="utf8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["role"] == "candidate"]
    if len(rows) != 300 or len({r["record_id"] for r in rows}) != 300:
        raise ValueError("Expected 300 distinct candidates")
    points = []
    for row in rows:
        a, b = float(row["fixed_R_E"]), float(row["opposed_R_E"])
        if not all(isfinite(x) and x > 0 for x in (a, b)):
            raise ValueError("Log axes require finite positive ratios")
        group = (("neither", "opposed_only"), ("fixed_only", "both"))[a >= 1][b >= 1]
        if group != row["comparison"] or row["old_extension"] not in ("0", "1"):
            raise ValueError(f"Inconsistent status for {row['record_id']}")
        points.append((a, b, group, int(row["old_extension"]), row["record_id"]))
    counts = Counter(p[2] for p in points)
    ringed = sum(p[3] for p in points)
    if ringed != 35:
        raise ValueError("Expected 35 historical extensions")
    agree = counts["both"] + counts["neither"]
    values = [v for p in points for v in p[:2]]
    low = min(0.01, min(values) / 1.18)
    high = max(1.5, max(values) * 1.18)

    def offset(value):
        return 500 * log10(value / low) / log10(high / low)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="700" viewBox="0 0 1080 700">',
        '<title>Agreement between two compression screens</title>',
        f'<desc>Each axis is relative to its own CM. {agree} of 300 decisions agree. '
        f'Rings identify {ringed} extensions under the original constraints.</desc>',
        '<rect width="1080" height="700" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]
    put = svg.append

    def text(x, y, label, size=17, anchor="start", bold=False, color="#132f43"):
        put(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(label))}</text>')

    text(32, 40, "Compression screening under two loading conditions", 29, bold=True)
    text(32, 71, "Each ratio divides the apparent modulus by CM under the same loading and support "
         "conditions. A ratio ≥ 1 passes.", 17)
    put('<rect x="98" y="108" width="500" height="500" fill="#f8fbfc" stroke="#93a8b4"/>')
    for decade in range(floor(log10(low)), floor(log10(high)) + 1):
        for digit in (1, 2, 5):
            tick = digit * 10.0 ** decade
            if not low <= tick <= high:
                continue
            x, y = 98 + offset(tick), 608 - offset(tick)
            style = ('stroke="#9b440b" stroke-width="1.8" stroke-dasharray="6 4"'
                     if tick == 1 else 'stroke="#d6e2e8"')
            put(f'<path d="M{x:.3f} 108v500 M98 {y:.3f}h500" {style}/>')
            text(x, 632, f"{tick:g}", 15, "middle", tick == 1)
            text(87, y + 5, f"{tick:g}", 15, "end", tick == 1)
    text(348, 669, "Fixed face at x = 0  ·  Modulus / CM (log scale)", 17, "middle")
    put('<g transform="translate(28 358) rotate(-90)">')
    text(0, 0, "Equal opposing pressures  ·  Modulus / CM (log scale)", 17, "middle")
    put('</g>')
    put('<path d="M98 608L598 108" stroke="#617989" stroke-width="1.5" stroke-dasharray="2 4"/>')
    put('<g id="candidates">')
    for a, b, group, old, key in sorted(points, key=lambda p: p[3]):
        ring = ' stroke="#15283f" stroke-width="1.4"' if old else ""
        label = f"{key} · Fixed {a:.5g} · Opposed {b:.5g} · {GROUPS[group][0]}"
        if old:
            label += " · Historical extension"
        put(f'<circle cx="{98+offset(a):.3f}" cy="{608-offset(b):.3f}" r="{4.7 if old else 3.2}" '
            f'fill="{GROUPS[group][1]}" fill-opacity=".66"{ring}><title>{escape(label)}</title></circle>')
    put('</g>')
    text(646, 132, "Paired modulus decisions", 22, bold=True)
    text(1046, 132, "Count", 16, "end", True)
    for i, (group, (title, color)) in enumerate(GROUPS.items()):
        y = 179 + i * 44
        put(f'<rect x="646" y="{y-13}" width="14" height="14" fill="{color}"/>')
        text(674, y, title, 18)
        text(1046, y, counts[group], 19, "end", True)
    put('<path d="M646 335h400M646 459h400" stroke="#cad8df"/>')
    text(646, 373, f"{agree} of 300 decisions agree", 23, bold=True)
    text(646, 406, f"{300-agree} candidates change classification when", 17)
    text(646, 430, "the loading and support conditions change.", 17)
    put('<path d="M646 492h34" stroke="#9b440b" stroke-width="2" stroke-dasharray="6 4"/>')
    text(693, 497, "CM thresholds", 16)
    put('<path d="M646 526h34" stroke="#617989" stroke-width="2" stroke-dasharray="2 4"/>')
    text(693, 531, "Equal normalized moduli", 16)
    put('<path d="M657 560a6 6 0 1 0 12 0a6 6 0 1 0 -12 0" fill="none" stroke="#15283f" stroke-width="1.6"/>')
    text(693, 565, f"{ringed} extensions under the original", 16)
    text(693, 587, "constraints, marked with rings", 16)
    text(646, 635, "Agreement measures sensitivity to the two", 16)
    text(646, 658, "conditions. Neither is a physical reference.", 16)
    put("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write a new SVG outside data/")
    target = parser.parse_args().out
    svg = render()
    if target:
        if target.resolve().is_relative_to((ROOT / "data").resolve()):
            parser.error("Choose an output outside data/")
        with target.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(svg)
        print(f"Wrote {target}")
    elif svg != OUT.read_text(encoding="utf8"):
        raise ValueError("Support agreement SVG differs from supported_screen.csv")
    else:
        print("Verified 300 paired decisions and 35 historical extensions.")
