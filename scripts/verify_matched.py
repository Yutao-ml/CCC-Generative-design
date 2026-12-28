"""Check source IDs, fields, responses, recalibration, review order and paired outcomes."""
from io import BytesIO
import csv
import hashlib
import json
import numpy as np
from PIL import Image
from image_store import image_bytes
from paired_analysis import ROOT, D, choose, results, matrix, _read_numeric_csv, torch
from dmegan_examples.registered import encode
from queue_review import plan, assess
from compare_policies import analyze, load_time


def read(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def compare(a,b):
    if isinstance(a,dict):
        if set(a) != set(b):
            raise ValueError('Result keys differ')
        for k,v in a.items():
            compare(v,b[k])
    elif isinstance(a,list):
        for value,expected in zip(a,b,strict=True):
            compare(value,expected)
    elif isinstance(a,float):
        np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-5)
    elif a!=b:
        raise ValueError(f'{a} differs from {b}')


def saved(name):
    return json.loads((D / (name+'.json')).read_text())


def inputs():
    mapping = read(D/'section_map.csv') + read(D/'recheck_map.csv')
    original = np.arange(501,10001)
    dev = np.random.default_rng(27019).choice(original,1200,replace=False)
    extra = np.random.default_rng(27021).choice(np.setdiff1d(original,dev),800,replace=False)
    np.testing.assert_array_equal([int(r['source_id']) for r in mapping],np.r_[dev,np.arange(1,501),extra])
    for key in ('png_sha256','uint8_sha256','source_id'):
        if len({r[key] for r in mapping}) != 2500:
            raise ValueError('Repeated or missing section')
    index = [r for r in read(ROOT/'data/image_index.csv') if r['group']=='dmegan']
    if [r['sha256'] for r in index] != [r['png_sha256'] for r in mapping[1200:1700]]:
        raise ValueError('Wrong PNG population')
    offset=0
    groups = {}
    for label, prefix, n in [('development','DEV',300),('holdout','VAL',125),
                             ('calibration','CAL',100),('prospective','TST',100)]:
        if prefix=='VAL':
            subset=[]
            for r in index:
                with Image.open(BytesIO(image_bytes(ROOT,r))) as image:
                    subset.append(encode(np.asarray(image)))
            fields = np.stack(subset).reshape(n,4,100,100)
        else:
            paths = ([D / f'development_{j}.npz' for j in (1,2,3)] if prefix=='DEV'
                     else [D / (label+'.npz')])
            pieces=[]
            for path in paths:
                with np.load(path, allow_pickle=False) as archive:
                    pieces.append(archive['fields'])
            fields=np.concatenate(pieces)
        if fields.dtype != np.uint8 or fields.shape != (n,4,100,100):
            raise ValueError('Invalid section shape')
        ids=[f'{prefix}{i+1:03d}' for i in range(n)]
        for run, stack in zip(ids,fields,strict=True):
            for j,field in enumerate(stack,1):
                row=mapping[offset]
                if (row['record_id'],int(row['section']),row['uint8_sha256']) != (
                        run,j,hashlib.sha256(field.tobytes()).hexdigest()):
                    raise ValueError('Section identity mismatch')
                offset+=1
        fn=D/(label+'.csv')
        if [r['run_id'] for r in read(fn)]!=ids:
            raise ValueError('Feature ID mismatch')
        x,y=_read_numeric_csv(fn)
        np.testing.assert_allclose(x,matrix(fields),rtol=0,atol=2e-7)
        np.testing.assert_allclose(y,load_time(label,ids),rtol=1e-10)
        groups[prefix]=(x,y)
    return groups


def main():
    torch.set_num_threads(2)
    groups=inputs()
    settings=choose(*groups['DEV'])
    compare(settings,saved('parameters'))
    scores=results(*groups['DEV'],*groups['VAL'],settings)
    compare(scores,saved('holdout_scores'))
    schedule=plan()
    compare(schedule,saved('queue_policy'))
    check,rows=assess(schedule)
    compare(check,saved('prospective_scores'))
    for r, stored in zip(rows, read(D/'review_outcomes.csv'),strict=True):
        compare(r[:1], list(stored.values())[:1])
        np.testing.assert_allclose(r[1:],list(map(float,list(stored.values())[1:])),rtol=1e-5)
    stats,rows=analyze()
    compare(stats,saved('policy_scores'))
    for r, stored in zip(rows, read(D/'paired_endpoints.csv'),strict=True):
        if list(map(str,r[:6])) != list(stored.values())[:6]:
            raise ValueError('Pairing mismatch')
        np.testing.assert_allclose(r[6:],list(map(float,list(stored.values())[6:])),rtol=1e-9)
    print('PASS: 2,500 disjoint indexed sections, 625 assemblies, 192 paired outcomes')
    print(json.dumps(dict(holdout=scores['matched_cv'],prospective=check,paired=stats),indent=2))


if __name__ == '__main__':
    main()
