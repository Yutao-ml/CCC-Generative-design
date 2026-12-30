"""Make or check the two-panel SVG directly from the released ranking table."""
import argparse
import csv
from math import log
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/peak_current.svg"


def render():
    with (ROOT/"data/peak_current/case_ranks.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="652" viewBox="0 0 1060 652">',
              '<title>Peak current density at 20 ms, predicted and simulated for cohorts S and T</title>',
              '<desc>Logarithmic axes. Blue circles mark common top-21 cases. Orange circles mark high FE cases missed by the model. The same 71-input regressor is used for both cohorts.</desc>',
              '<rect width="1060" height="652" fill="#ffffff"/>',
              '<g font-family="Arial, Helvetica, sans-serif" fill="#142e43">']
    put = pieces.append

    def text(x, y, msg, size=15, anchor='middle', weight=400):
        put(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{msg}</text>')

    text(530,33,'Peak current density at 20 ms',24,weight=700)
    text(530,57,'Same 71-input model  ·  2,048 assemblies per cohort  ·  Logarithmic axes',16)
    put('<text transform="translate(22 317) rotate(-90)" text-anchor="middle" font-size="17">Predicted peak (A/cm²)</text>')
    width,top = 390,117
    def pos(v):
        if not 50 <= v <= 4000:
            raise ValueError('Axis bounds must cover every point')
        return width * log(v/50) / log(80)
    for left,g,caption in [(99,'S','S   /   Model selection'),(611,'T','T   /   Fixed-model retest')]:
        local = [r for r in rows if r["group"]==g]
        if len(local)!=2048:
            raise ValueError("Unexpected group size")
        text(left+width/2,93,caption,18,weight=700)
        x=lambda v:left+pos(v)
        y=lambda v:top+width-pos(v)
        put(f'<rect x="{left}" y="{top}" width="{width}" height="{width}" fill="#f7fafc" stroke="#8293a1"/>')
        for tick in (50,100,200,500,1000,2000,4000):
            put(f'<path d="M{x(tick):.2f} {top}v{width} M{left} {y(tick):.2f}h{width}" stroke="#d8e2e8" fill="none"/>')
            text(round(x(tick),1),top+width+22,str(tick),13)
            text(left-10,round(y(tick)+4,1),str(tick),13,'end')
        put(f'<path d="M{left} {top+width}l{width} -{width}" stroke="#42556a" stroke-dasharray="6 4" stroke-width="1.5"/>')
        layers=[[],[],[]]
        for r in local:
            fe = float(r["FE_J_A_cm2"])
            pred = float(r["matched_revised71_J_A_cm2"])
            category = (0 if int(r["FE_rank"])>21 else
                        1 if int(r["matched_revised71_rank"])<=21 else 2)
            style=['r="1.9" fill="#637f95" opacity=".27"',
                   'r="4.4" fill="#047a83" stroke="white" stroke-width=".8"',
                   'r="4.4" fill="#be4c22" stroke="white" stroke-width=".8"'][category]
            layers[category].append(f'<circle cx="{x(fe):.2f}" cy="{y(pred):.2f}" {style}/>')
        for layer in layers:
            pieces.extend(layer)
        text(left+12,top+24,f'{len(layers[1])} of 21 highest FE peaks identified',15,'start',700)
        text(left+width/2,560,'Finite-element peak (A/cm²)',17)
    for loc,color,msg in [(62,'#047a83','Top 21 in both rankings'),(359,'#be4c22','Top 21 by FE only'),(612,'#637f95','Other FE cases')]:
        put(f'<circle cx="{loc}" cy="604" r="5" fill="{color}"/>')
        text(loc+15,609,msg,15,'start')
    put('<path d="M818 604h34" stroke="#42556a" stroke-dasharray="6 4" stroke-width="1.5"/>')
    text(865,609,'Equal values',15,'start')
    text(530,638,'Within each cohort, the highest 1% is rounded up to 21 assemblies.',14)
    put('</g></svg>')
    return '\n'.join(pieces)+'\n'


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,help='Write the plot to a new file outside data/')
    target=parser.parse_args().out
    svg=render()
    if target:
        if target.resolve().is_relative_to(ROOT/'data'):
            parser.error('Choose an output outside data/')
        with target.open('x',encoding='utf8',newline='\n') as f:
            f.write(svg)
    elif svg != OUT.read_text(encoding='utf8'):
        raise ValueError('The SVG differs from the case ranks')
    print("Both groups rendered with all 4,096 observations.")
