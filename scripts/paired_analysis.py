"""Refit one frozen soft21 ensemble and evaluate disjoint, matched assemblies."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from validate_surrogate import ROOT, fit, GRID, score, _read_numeric_csv, differentiable_volume_fingerprint
from dmegan_examples.agent_feedback import FEATURE_COLUMNS, TARGET_COLUMNS

D = ROOT / 'data/paired'
CFG = json.loads((ROOT / 'configs/agent_training.json').read_text())['parameters']


def matrix(fields):
    x = np.round(fields.astype(float) / 255., 6)
    with torch.no_grad():
        values = torch.as_tensor(x, dtype=torch.float32).reshape(-1, 1, 100, 100)
        return differentiable_volume_fingerprint(values).numpy().astype(float)


def choose(x, y):
    loss = np.zeros(len(GRID))
    ids = np.arange(len(x))
    for test in np.array_split(np.random.default_rng(27020).permutation(ids), 5):
        train = np.setdiff1d(ids, test)
        scale = y[train].std(axis=0)
        for j, params in enumerate(GRID):
            p, _ = fit(x, y, train, test, CFG, params)
            loss[j] += (((y[test] - p) / scale) ** 2).sum()
    loss /= y.size
    g, r = GRID[int(np.argmin(loss))]
    return dict(gamma=g, ridge=r, folds=5, seed=27020, normalized_mse=loss.min(),
                grid=[dict(gamma=a, ridge=b, mse=e) for (a, b), e in zip(GRID, loss)])


def predict(x, y, query, params):
    n = len(x)
    return fit(np.vstack((x, query)), np.vstack((y, np.zeros((len(query), 2)))),
               np.arange(n), np.arange(n, n + len(query)), CFG, params)


def results(x, y, q, targets, settings):
    base = _read_numeric_csv(ROOT / 'data/agent/feedback_soft21.csv')
    answer = {}
    for name, (dx, dy), params in [('historical', base, None), ('matched', (x, y), None),
                                    ('matched_cv', (x, y), (settings['gamma'], settings['ridge']))]:
        p, sd = predict(dx, dy, q, params)
        stats = {}
        for i, channel in enumerate(TARGET_COLUMNS):
            t = targets[:, i]
            s = score(t, p[:, i], sd[:, i], dy[:, i].mean(), np.median(dy[:, i]))
            s['observed_max'] = float(t.max())
            s['prediction_at_observed_max'] = float(p[t.argmax(), i])
            s['max_id'] = f'VAL{t.argmax()+1:03d}'
            stats[channel] = s
        answer[name] = stats
    return answer
