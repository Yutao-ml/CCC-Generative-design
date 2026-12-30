"""Recompute decision quality for historical, matched and larger-sample soft21 fits."""
import argparse
import csv
import json
import math
from pathlib import Path
import hashlib
import numpy as np
import torch

from paired_analysis import ROOT, D, CFG, matrix, choose, predict, _read_numeric_csv
from validate_surrogate import load_data
from validate_holdout import inputs, responses
from verify_cohort_s import observed, read_csv, HISTORY, IDS, FITS, metrics
from compare_policies import keys, load_time

DATA = ROOT / "data"
DEST = DATA / 'transfer'
SCALE = np.array([CFG['physics_target_jmax'], CFG['physics_target_cum_delta_t']])
BETA = CFG['physics_ucb_beta']


def penalty(y):
    return np.logaddexp(0., y / SCALE - 1.).mean(axis=1)


def triple_accuracy(truth, score):
    """Exact agreement on the worst member over all unordered triples, no replacement.

    Ascending case index breaks ties in both rankings (last wins). Each common
    winner contributes all unordered pairs it outranks under both orderings.
    A Fenwick tree counts these pairs without enumerating triples.
    """
    n = len(truth)
    if n < 3 or len(score) != n or not np.isfinite([truth,score]).all():
        raise ValueError("Invalid triple input")
    rank = np.argsort(np.argsort(score, kind='stable'), kind='stable')+1
    tree = [0]*(n+1)
    wins = 0
    for i in np.argsort(truth, kind='stable'):
        k = int(rank[i])
        count = 0
        while k:
            count += tree[k]
            k -= k & -k
        wins += math.comb(count, 2)
        k = int(rank[i])
        while k <= n:
            tree[k] += 1
            k += k & -k
    return wins/math.comb(n, 3)


def overlap(truth, score, k):
    top = lambda z: set(np.argsort(z, kind='stable')[-k:])
    return len(top(truth) & top(score))


def diagnostic(y, p, sd):
    if y.shape != p.shape or p.shape != sd.shape or (sd < 0).any():
        raise ValueError("Score shape or spread")
    risk, ucb = penalty(y), p + BETA*sd
    joint = penalty(ucb)
    n = len(y)
    k = math.ceil(n/100)
    d = math.ceil(n/10)
    q = metrics(y, p)
    return dict(n=n, r2_J=q['r2_J'], r2_I=q['r2_I'], mae_J=q['mae_J_A_cm2'], mae_I=q['mae_I_K_s'],
                J_top1_n=k, J_top1_hits=overlap(y[:,0],p[:,0],k),
                J_top10_n=d, J_top10_hits=overlap(y[:,0],p[:,0],d),
                J_top10_upper_hits=overlap(y[:,0],ucb[:,0],d),
                joint_top10_hits=overlap(risk,joint,d),
                current_triples=triple_accuracy(y[:,0],ucb[:,0]),
                joint_triples=triple_accuracy(risk,joint),
                thermal_only_triples=triple_accuracy(risk,ucb[:,1]),
                current_only_triples=triple_accuracy(risk,ucb[:,0]),
                nonpositive=int(np.sum((p<=0).any(1))))


def transfer_groups():
    """Verify cohort order, the 21 inputs, and the FE integration rule."""
    with np.load(DATA/'cohort_s/fit_inputs.npz', allow_pickle=False) as a:
        x, y = a['train_x'][:,:21].copy(), a['train_y']
        xs = a['test_x'][:,:21].copy()
        ids_s = a['ids'].tolist()
        hashes = a['fields_sha256'].tolist()
    if ids_s != IDS:
        raise ValueError("S inputs out of order")
    dev = _read_numeric_csv(D/'development.csv')
    for v, t in zip((x, y),dev,strict=True):
        np.testing.assert_allclose(v[:300], t, rtol=1e-10, atol=1e-10)
    groups = {}
    seen = set()
    for file in ('section_map.csv','recheck_map.csv'):
        with (D/file).open() as f:
            seen.update(bytes.fromhex(r['uint8_sha256']) for r in csv.DictReader(f))
    if len(seen) != 2500:
        raise ValueError("Development section inventory")
    for name in ('S','T','Z'):
        if name == 'S':
            section_digests = []
            for i in range(32):
                with np.load(DATA/f'cohort_s/draw_{i+1:02d}.npz', allow_pickle=False) as a:
                    stacks = a['fields']
                np.testing.assert_allclose(matrix(stacks),xs[i*64:(i+1)*64],atol=2e-7,rtol=0)
                if [hashlib.sha256(v.tobytes()).hexdigest() for v in stacks] != hashes[i*64:(i+1)*64]:
                    raise ValueError("S stack identity mismatch")
                section_digests.extend(hashlib.sha256(v.tobytes()).digest() for v in stacks.reshape(-1,100,100))
            truth = observed(read_csv(DATA/'cohort_s/S_history.csv', HISTORY)[1])
            _, rows = read_csv(DATA/'cohort_s/predictions.csv')
            if [r[0] for r in rows] != IDS or [r[1] for r in rows] != hashes:
                raise ValueError("S forecasts out of order")
            archived = dict(zip(FITS,np.asarray([r[2:] for r in rows],float).reshape(len(IDS),5,2).transpose(1,0,2)))
            test = xs
        else:
            n = 2048 if name == 'T' else 8192
            with np.load(DEST/(name+'.npz'),allow_pickle=False) as group:
                ids = group['ids'].tolist()
                if (ids != [f'{name}{i+1:04d}' for i in range(n)] or
                        len(set(group['stack_sha256'].tolist())) != n):
                    raise ValueError("Unrecognized follow-up cases")
                test = group['x21'].astype(float)
                if test.shape != (n,21) or not np.isfinite(test).all():
                    raise ValueError("Invalid test inputs")
                raw = group['history']
                truth = observed([[k,*r] for k,arr in zip(ids,raw,strict=True) for r in arr],ids)
                np.testing.assert_allclose(truth,group['observed'],rtol=1e-9,atol=1e-10)
                section_digests = [r.tobytes() for r in group['section_sha256'].reshape(-1,32)]
                archived = dict(zip(group['methods'].tolist(),group['forecast'].transpose(1,0,2),strict=True))
        new = set(section_digests)
        if len(new) != len(test)*4 or seen & new:
            raise ValueError("Repeated section digest within or across evaluation cohorts")
        seen.update(new)
        groups[name] = (test,truth,archived)
    all_x = np.vstack([x]+[t[0] for t in groups.values()])
    if len(np.unique(all_x,axis=0)) != len(all_x):
        raise ValueError("Duplicate 21-input vectors across fit and evaluation")
    return x, y, groups


def influence(y,p):
    """Range over deletion of every single row. The full-sample statistic is primary."""
    n = len(y)
    sse = (p-y)**2
    ss = (y-y.mean())**2
    leave = 1-(sse.sum()-sse)/(ss.sum()-ss*n/(n-1))
    i = int(ss.argmax())
    return dict(r2_J=1-sse.sum()/ss.sum(), largest_share=ss[i]/ss.sum(),
                r2_J_loo_min=leave.min(), r2_J_loo_max=leave.max(),
                largest_row=i+1, without_largest=leave[i])


def run():
    torch.set_num_threads(1)
    _, _, hx, hy = load_data(ROOT)
    nids, query = inputs(ROOT)
    x, y, groups = transfer_groups()
    # No outcomes outside the fitting prefix enter parameter selection.
    settings = choose(x,y)
    pars = (settings['gamma'], settings['ridge'])
    print('Selected on the 5,060 development cases:',pars,flush=True)
    har = (CFG['physics_rff_gamma'],CFG['physics_ridge'])
    cv = json.loads((D/'parameters.json').read_text())
    dev = (cv['gamma'],cv['ridge'])
    models = dict(historical300=(hx,hy,har), matched300=(x[:300],y[:300],dev),
                  larger5060=(x,y,dev), tuned5060=(x,y,pars))
    rows, effects, cases = [], [], []
    def evaluate(label, fit, q, truth, ids=None):
        a,b,c = models[fit]
        p,sd = predict(a,b,q,c)
        rows.append(dict(group=label,fit=fit,gamma=c[0],ridge=c[1],**diagnostic(truth,p,sd)))
        if ids is not None:
            for key, obs, mu, ss in zip(ids,truth,p,sd,strict=True):
                cases.append(dict(group=label,fit=fit,id=key,FE_J=obs[0],FE_I=obs[1],
                                  J=mu[0],I=mu[1],sd_J=ss[0],sd_I=ss[1],
                                  FE_penalty=penalty(obs[None,:])[0],
                                  upper_penalty=penalty((mu+BETA*ss)[None,:])[0]))
        return p
    pre = evaluate('NEW','historical300',query,responses(ROOT,nids),nids)
    old = read_csv(DATA/'validation/holdout_predictions.csv')[1]
    np.testing.assert_allclose(pre,np.array([[r[3],r[5]] for r in old],float),rtol=1e-5)
    for label,(query,truth,archived) in groups.items():
        for fit in models:
            p = evaluate(label,fit,query,truth,[f'{label}{i+1:04}' for i in range(len(query))])
            if fit=='matched300':
                np.testing.assert_allclose(p,archived['original21'],atol=0.002,rtol=1e-5)
        for tag,p in archived.items():
            m = metrics(truth,p)
            effects.append(dict(group=label,fit=tag,n=len(p),r2_I=m['r2_I'],**influence(truth[:,0],p[:,0])))
    return {'decisions.csv': rows, 'case_scores.csv': cases, 'influence.csv':effects,
            'fit_grid.csv':settings['grid']}


def check(tables, out=None):
    if out:
        if out.resolve().is_relative_to(DATA.resolve()):
            raise ValueError("Use a new directory outside data")
        out.mkdir(parents=True,exist_ok=False)
    for key,rows in tables.items():
        if out:
            with (out/key).open('w',encoding='utf8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
                w.writeheader()
                w.writerows(rows)
        else:
            with (DEST/key).open(encoding='utf8',newline='') as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != list(rows[0]):
                    raise ValueError("Incorrect result schema")
                values=list(reader)
            cols = [k for k,v in rows[0].items() if not isinstance(v,str)]
            for fld in set(rows[0])-set(cols):
                if [r[fld] for r in rows] != [r[fld] for r in values]:
                    raise ValueError("Case or group labels differ")
            block=lambda records: np.array([[r[fld] for fld in cols] for r in records],float)
            np.testing.assert_allclose(block(rows),block(values),rtol=2e-5,atol=1e-5,err_msg=key)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    tables=run()
    check(tables,args.out)
    for r in tables['decisions.csv']:
        print(r['group'],r['fit'],*(round(r[k],5) for k in ('r2_J','r2_I','joint_triples','thermal_only_triples')),
              r['J_top1_hits'],r['J_top1_n'])
