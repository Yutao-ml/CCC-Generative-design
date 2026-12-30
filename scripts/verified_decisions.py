"""Check 21-input predictions against complete FE records before assigning a rank."""
from collections import defaultdict
from pathlib import Path
import csv
import numpy as np
import argparse
from decision_check import DATA, DEST, penalty
from verify_cohort_s import HISTORY, read_csv, observed


def ranked(ids, histories, forecast):
    """Require a complete cohort. Only observed responses determine the final order."""
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty or repeated IDs")
    if ids != [r['id'] for r in forecast]:
        raise ValueError('Forecast keys or order differ from the scheduled cohort')
    y = observed(histories, ids)
    f = np.asarray([[r['FE_J'], r['FE_I']] for r in forecast], float)
    np.testing.assert_allclose(f,y,rtol=1e-9,atol=1e-9)
    priority = np.asarray([r['upper_penalty'] for r in forecast],float)
    if not np.isfinite(priority).all():
        raise ValueError("Invalid queue scores")
    order = lambda x: 1+np.argsort(np.argsort(x, kind='stable'))
    k = int(np.ceil(len(y)/100))
    return [dict(id=i, queue=int(q), FE_J_A_cm2=j, FE_I_K_s=t,
                 FE_loss=s, FE_rank=int(pos), FE_highest_1pct_J=int(h<=k))
            for i,q,(j,t),s,pos,h in zip(ids,order(-priority),y,penalty(y),order(penalty(y)),
                                          order(-y[:,0]),strict=True)]


def all_rows():
    data = defaultdict(list)
    with (DEST/'case_scores.csv').open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            if r['fit']=='matched300':
                data[r['group']].append(r)
    if set(data) != {'S','T','Z'}:
        raise ValueError("Missing or extra groups")
    for group in ('S','T','Z'):
        ids=[f'{group}{i:04d}' for i in range(1,(8192 if group=='Z' else 2048)+1)]
        if group=='S':
            series=read_csv(DATA/'cohort_s/S_history.csv',HISTORY)[1]
        else:
            with np.load(DEST/(group+'.npz'),allow_pickle=False) as f:
                series=[[i,*v] for i,rows in zip(f['ids'].tolist(),f['history'],strict=True) for v in rows]
        ranks=ranked(ids,series,data[group])
        print(f"{group}: {len(ranks)} FE pairs, {sum(r['FE_highest_1pct_J'] for r in ranks)} high-current flags")
        yield from ranks


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,help='Write a new CSV file outside data/')
    target=cli.parse_args().out
    results=list(all_rows())
    if target:
        if target.resolve().is_relative_to(DATA.resolve()):
            cli.error('Use a new file outside data/')
        with target.open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=results[0].keys(),lineterminator='\n')
            w.writeheader()
            w.writerows(results)
    else:
        with (DEST/'verified_order.csv').open(encoding='utf8') as f:
            rows=csv.DictReader(f)
            for a,b in zip(rows,results,strict=True):
                if a['id']!=b['id']:
                    raise ValueError('Case order mismatch')
                np.testing.assert_allclose([float(a[k]) for k in b if k!='id'],
                                           [v for k,v in b.items() if k!='id'],rtol=1e-10)
        print("FE ranking verified. No case is eliminated at the prediction stage.")
