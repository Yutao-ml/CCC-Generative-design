"""Verify the numerical update from the archived face and holdout exports."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'


def table(name):
    with (DATA / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def by_id(name):
    rows = table(name)
    indexed = {r['record_id']: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError(f'Duplicate IDs in {name}')
    return indexed


def compression():
    faces = by_id('validation/original_support_faces.csv')
    legacy = by_id('responses/mechanical_response.csv')
    records = by_id('relative/face_screen.csv')
    if len(faces) != 302 or faces.keys() != legacy.keys() or records.keys() != faces.keys():
        raise ValueError('The three face exports must refer to the same 302 assemblies')
    d = {}
    for key, row in faces.items():
        if (row['support_id'] != 'rigid_motion_suppression'
                or float(row['pressure_Pa']) != 1e6 or float(row['length_um']) != 60):
            raise ValueError(f'Unexpected mechanical case {key}')
        delta = float(row['opposite_ux_um']) - float(row['loaded_ux_um'])
        if not delta or not math.isfinite(delta):
            raise ValueError(f'Invalid displacement difference for {key}')
        d[key] = delta
        if not math.isclose(0.060 / abs(delta), float(records[key]['original_eq19_GPa'])):
            raise ValueError(f'Inconsistent two-face modulus for {key}')
    ref = 'CM_selected'
    single = lambda k: float(legacy[k]['compressive_modulus_GPa'])
    ids = [k for k in legacy if legacy[k]['role'] == 'candidate']
    if len(ids) != 300 or d[ref] <= 0:
        raise ValueError('Invalid candidate count or CM sign')
    states = {k: 'review' if d[k] <= 0 else 'pass' if d[k] <= d[ref] else 'fail' for k in ids}
    if any(records[k]['original_sign_screen'] != states[k] for k in ids):
        raise ValueError('The signed decision differs from the source displacements')
    return dict(legacy_CM_GPa=round(single(ref),6), legacy_pass=sum(single(k)>=single(ref) for k in ids),
                relative_CM_GPa=round(.060/d[ref],6), magnitude_pass=sum(abs(d[k])<=d[ref] for k in ids),
                signed_counts={s:list(states.values()).count(s) for s in ('pass','fail','review')},
                joint_pass=sum(states[k]=='pass' and int(records[k]['ET_pass'])==1 for k in ids))


def scores(actual, predicted):
    if len(actual) != 60 or predicted.keys() != actual.keys():
        raise ValueError('Expected 60 matched cases')
    if not all(math.isfinite(v) for v in [*actual.values(),*predicted.values()]):
        raise ValueError('Nonfinite values')
    avg = mean(actual.values())
    errors = [predicted[k]-v for k,v in actual.items()]
    top = lambda d: set(sorted(d, key=lambda k:(-d[k],k))[:6])
    return dict(R2=round(1-sum(e**2 for e in errors)/sum((v-avg)**2 for v in actual.values()),6),
                MAE_A_cm2=round(mean(abs(e) for e in errors),6),
                top_six_hits=len(top(actual) & top(predicted)),
                prediction_at_FE_max_A_cm2=round(predicted[max(actual,key=actual.get)],6))


def current():
    estimates = by_id('validation/holdout_predictions.csv')
    expected = {f'NEW_{i:03}' for i in range(1,61)}
    if set(estimates) != expected:
        raise ValueError('Unexpected holdout population')
    truth = {}
    for r in table('validation/holdout_history.csv'):
        k = r['record_id']
        if k in expected and float(r['time_ms']) == 20:
            if k in truth:
                raise ValueError('Duplicate peak time')
            truth[k] = float(r['Jmax_A_cm2'])
    if set(truth) != expected or any(not math.isclose(v,float(estimates[k]['Jmax_A_cm2']))
                                     for k,v in truth.items()):
        raise ValueError('Endpoint mismatch')
    output = dict(n=60, FE_max_id=max(truth,key=truth.get), FE_max_A_cm2=round(max(truth.values()),6))
    train = table('agent/feedback_soft21.csv')
    if len(train) != 300:
        raise ValueError('Historical fitting population changed')
    constant = median(float(r['Jmax_20ms_A_cm2']) for r in train)
    output['training_median_MAE_A_cm2'] = round(mean(abs(v-constant) for v in truth.values()),6)
    for label in ('original','refit'):
        column = label + '_prediction_Jmax_20ms_A_cm2'
        output[label] = scores(truth,{k:float(r[column]) for k,r in estimates.items()})
    return output


def main():
    results = dict(compression=compression(), current=current())
    saved = json.loads((DATA/'update_metrics.json').read_text(encoding='utf8'))
    if results != saved:
        raise ValueError('Recomputed values differ from the correction notice')
    print(json.dumps(results,indent=2))


if __name__ == '__main__':
    main()
