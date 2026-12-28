"""Rank only complete FE pairs, keeping the pre-solve queue and the verified order distinct."""
import csv
import numpy as np
import json
from paired_analysis import D, predict, CFG, _read_numeric_csv
from compare_policies import load_time
from queue_review import priority, verified_loss


def rank(values):
    order = np.argsort(values,kind='stable')
    return np.argsort(order) + 1


def screen():
    x, y = _read_numeric_csv(D/'development.csv')
    q, endpoints = _read_numeric_csv(D/'holdout.csv')
    settings = json.loads((D/'parameters.json').read_text())
    policy = json.loads((D/'queue_policy.json').read_text())
    mean, sd = predict(x,y,q,(settings['gamma'],settings['ridge']))
    positions = np.argsort(priority(mean,sd,policy)) + 1
    ids = [f'VAL{i:03d}' for i in range(1,len(q)+1)]
    fe = load_time('holdout',ids)
    np.testing.assert_allclose(fe,endpoints,atol=1e-9,rtol=0)
    loss = verified_loss(fe)
    ranks = rank(loss)
    rows=[]
    for i,key in enumerate(ids):
        rows.append(dict(run_id=key, review_order=int(positions[i]),
                         J_pred_A_cm2=float(mean[i,0]), J_spread_A_cm2=float(sd[i,0]),
                         integral_pred_K_s=float(mean[i,1]), integral_spread_K_s=float(sd[i,1]),
                         J_FE_A_cm2=float(fe[i,0]), integral_FE_K_s=float(fe[i,1]),
                         verified_loss=float(loss[i]), verified_rank=int(ranks[i])))
    return rows


def check():
    with (D/'verified_screen.csv').open(newline='') as f:
        stored=list(csv.DictReader(f))
    for row, original in zip(screen(),stored,strict=True):
        if original['run_id']!=row['run_id']:
            raise ValueError('Inconsistent FE row order')
        for key in row:
            if key!='run_id':
                np.testing.assert_allclose(float(original[key]),row[key],rtol=1e-5,atol=1e-6)
    print('PASS: 125 complete electrothermal records ranked by verified endpoints')


if __name__=='__main__':
    check()
