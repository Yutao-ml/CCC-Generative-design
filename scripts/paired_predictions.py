"""Check predicted and FE changes in every archived paired continuation."""
import argparse
from pathlib import Path
import csv
import json
import hashlib
import numpy as np
from decision_check import DATA, D, BETA, penalty, matrix, predict, _read_numeric_csv
from verify_matched import read


def evaluate():
    xy = _read_numeric_csv(D / 'development.csv')
    settings = json.loads((D / 'parameters.json').read_text())
    par = (settings['gamma'],settings['ridge'])
    fe = {r['run_id']: (r['stack_sha256'],float(r['J_FE_A_cm2']),float(r['T_FE_K_s']))
          for r in read(D / 'paired_endpoints.csv')}
    for r in read(DATA / 'decay/branch_pairs.csv'):
        fe[r['D_id']] = r['D_sha256'],float(r['D_J']),float(r['D_I'])
    group = {}
    for arm in 'BZFAD':
        file = DATA / 'decay/draws_D3.npz' if arm=='D' else D / ('draws_'+arm+'.npz')
        with np.load(file,allow_pickle=False) as packed:
            fields = packed['fields']
        if fields.shape != (16 if arm=='D' else 48,4,100,100):
            raise ValueError("Missing stacks")
        p,sd = predict(*xy,matrix(fields),par)
        for i,stack in enumerate(fields):
            key = f'{arm}{3 if arm=="D" else 1+i//16}_{1+i%16:03d}'
            digest,j,t = fe[key]
            if hashlib.sha256(stack.tobytes()).hexdigest()!=digest:
                raise ValueError("FE case mismatch")
            group[key] = np.array([*p[i],penalty((p+BETA*sd)[i:i+1])[0],
                                   j,t,penalty(np.array([[j,t]]))[0]])
    if set(group)!=set(fe):
        raise ValueError("Incomplete response pairs")
    output=[]
    for other in 'BZFD':
        diff=[]
        for key, values in group.items():
            if key[0]!='A' or (other=='D' and key[1]!='3'):
                continue
            control=other+key[1:]
            delta=values-group[control]
            diff.append(delta)
            output.append(dict(A_id=key,other_id=control,**dict(zip(
                ('pred_J_change','pred_I_change','upper_loss_change','FE_J_change',
                 'FE_I_change','FE_loss_change'),delta,strict=True))))
        diff=np.array(diff)
        print(other,len(diff),'decreases',(diff<0).sum(0),'direction agreements',
              (np.sign(diff[:,:3])==np.sign(diff[:,3:])).sum(0))
    return output


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    out=parser.parse_args().out
    rows=evaluate()
    if out:
        if out.resolve().is_relative_to(DATA):
            parser.error('Choose a new file outside data/')
        with out.open('x',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    else:
        expected = read(DATA/'decay/paired_predictions.csv')
        for a,b in zip(rows,expected,strict=True):
            if (a['A_id'],a['other_id']) != (b['A_id'],b['other_id']):
                raise ValueError("Case mismatch")
            cols = list(a)[2:]
            np.testing.assert_allclose([a[k] for k in cols],[float(b[k]) for k in cols],
                                       rtol=2e-5,atol=2e-4)
