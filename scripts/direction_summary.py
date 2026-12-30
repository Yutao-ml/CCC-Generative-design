"""Compare both perturbations against one another and the unmodified FE baseline."""
import math
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'data'


def read(file):
    with (ROOT / file).open(encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def sign_test(differences):
    signs = np.sign(differences)
    n = int(sum(signs != 0))
    k = min(int(sum(signs < 0)),int(sum(signs > 0)))
    return min(1.,2*sum(math.comb(n,j) for j in range(k+1))/2**n)


def describe(d):
    return dict(lower=int(sum(d<0)), tied=int(sum(d==0)), mean=float(d.mean()),
                median=float(np.median(d)), two_sided_sign_p=sign_test(d),
                loo_mean_range=[float(f(d.sum()-d)/(len(d)-1)) for f in [min,max]])


def report():
    baseline = read('validation/holdout_predictions.csv')
    keep = [max(baseline[i:i+3], key=lambda r:float(r['original_predicted_penalty']))
            for i in range(0,60,3)]
    keys = [r['record_id'] for r in keep]
    data = {}
    for label,prefix in [('original',''),('refit','refit_')]:
        rows = [r for r in read('directions/'+prefix+'paired.csv') if r['sign']!='0']
        if [r['source'] for r in rows] != [k for k in keys for _ in range(2)] or [
                int(r['sign']) for r in rows] != [-1,1]*20:
            raise ValueError("Different active stack or sign order")
        for endpoint, column in [('J_FE_A_cm2','Jmax_A_cm2'),('I_FE_K_s','temperature_range_integral_K_s'),
                                 ('FE_penalty','observed_penalty')]:
            y = np.array([float(r[endpoint]) for r in rows]).reshape(-1,2)
            base = np.array([float(r[column]) for r in keep])
            data.setdefault(endpoint,{})[label] = dict(minus=y[:,0],plus=y[:,1],baseline=base)
    result = {}
    for endpoint,pair in data.items():
        out = result[endpoint] = {}
        for method,v in pair.items():
            out[method] = dict(minus_vs_plus=describe(v['minus']-v['plus']),
                               minus_vs_original_field=describe(v['minus']-v['baseline']))
        out['refit_minus_original_downhill'] = describe(pair['refit']['minus']-pair['original']['minus'])
    return result


if __name__=='__main__':
    computed = report()
    stored = json.loads((ROOT / 'directions/contrast.json').read_text(encoding='utf8'))
    for ep, values in computed.items():
        for fit in ('original','refit'):
            v = values[fit]
            print(ep,fit,'below opposite',v['minus_vs_plus']['lower'],
                  'below unmodified',v['minus_vs_original_field']['lower'])
    if computed != stored:
        raise ValueError("Paired summaries do not match")
