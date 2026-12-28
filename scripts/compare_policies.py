"""Audit unselected, noise-paired generation using FE outputs only for outcome scoring."""
import csv
import json
import hashlib
import numpy as np
from paired_analysis import D
from queue_review import verified_loss

ARMS = 'BZFA'
N = 16
REPS = 3


def load_time(name, ids):
    with (D / (name + '_time.csv')).open() as f:
        rows = list(csv.reader(f))[1:]
    if [r[0] for r in rows] != [k for k in ids for _ in range(6)]:
        raise ValueError('Missing or reordered run IDs')
    v = np.array([r[1:] for r in rows], float).reshape(len(ids), 6, 6)
    if not np.isfinite(v).all() or not np.all(v[:, :, 0] == np.arange(6) * 10):
        raise ValueError('Inconsistent output times')
    np.testing.assert_allclose(v[:, :, 1]-v[:, :, 2], v[:, :, 3], atol=1e-8)
    if np.any(v[:, :, 5] < v[:, :, 4] - 1e-7):
        raise ValueError('Peak below mean')
    return np.stack([v[:, 2, 5], np.trapezoid(v[:, :, 3], dx=.01, axis=1)], axis=1)


def keys(key):
    return [f'{key}{rep}_{j:03d}' for rep in range(1, REPS+1) for j in range(1, N+1)]


def analyze():
    with (D / 'controller_windows.csv').open() as f:
        logs = list(csv.DictReader(f))
    if len(logs) != REPS * 3 * 16:
        raise ValueError('Incomplete trajectories')
    for rep in range(1, REPS+1):
        for arm in 'ZFA':
            subset = [v for v in logs if v['branch'] == f'{arm}{rep}']
            if [int(q['epoch']) for q in subset] != list(range(271,287)):
                raise ValueError('Incorrect trajectory length')
            gains = np.array([float(q['feedback_gain']) for q in subset])
            if arm in 'ZF':
                np.testing.assert_allclose(gains, 0. if arm == 'Z' else .08)
            if arm == 'A' and np.ptp(gains[:-1]) == 0:
                raise ValueError('No adaptive action')
    for rep in range(1,REPS+1):
        initial = [float(v['surrogate_risk_ucb']) for v in logs
                   if v['branch'][1:]==str(rep) and int(v['epoch'])==271]
        np.testing.assert_allclose(initial, initial[0], atol=1e-7)
    all_y = load_time('policies', [k for key in ARMS for k in keys(key)])
    ys = dict(zip(ARMS, np.split(all_y, len(ARMS))))
    losses = {k: verified_loss(y) for k,y in ys.items()}
    summary, rows = {}, []
    seen = set()
    for arm, y in ys.items():
        loss = losses[arm]
        with np.load(D / ('draws_' + arm + '.npz'), allow_pickle=False) as f:
            fields = f['fields']
        if fields.shape != (N*REPS, 4, 100, 100) or fields.dtype != np.uint8:
            raise ValueError('Invalid field archive')
        for i, run in enumerate(keys(arm)):
            digest = hashlib.sha256(fields[i].tobytes()).hexdigest()
            if digest in seen:
                raise ValueError('Duplicate stack')
            seen.add(digest)
            rows.append([run, 6101+i//N, 8101+i//N, 9101+i//N, i%N+1, digest,
                         *y[i], loss[i], fields[i].mean()/255])
        summary[arm] = dict(count=len(y), mean_J=float(y[:,0].mean()), mean_integral=float(y[:,1].mean()),
                            mean_loss=float(loss.mean()), median_loss=float(np.median(loss)),
                            q90_loss=float(np.quantile(loss,.90)), mean_intensity=float(fields.mean()/255),
                            sd_section_intensity=float(fields.mean(axis=(2,3)).std()/255),
                            seed_means=loss.reshape(REPS,N).mean(1).tolist())
    for key in 'BZF':
        diff = losses['A'] - losses[key]
        summary['A_minus_'+key] = dict(mean=float(diff.mean()), median=float(np.median(diff)),
                                    seed_means=diff.reshape(REPS,N).mean(1).tolist(),
                                    lower_count=int(sum(diff<0)), paired_n=len(diff))
    return summary, rows


if __name__ == '__main__':
    print(json.dumps(analyze()[0], indent=2))
