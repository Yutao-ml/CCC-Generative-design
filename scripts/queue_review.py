"""Prioritize independent FE review using a lower score quantile among calibration positives."""
import math
import numpy as np
from paired_analysis import D, CFG, predict, _read_numeric_csv, json
from validate_surrogate import score
from dmegan_examples.agent_feedback import TARGET_COLUMNS


def cut(scores, positive, tolerance=0.10):
    values = np.sort(scores[positive])
    k = math.floor((len(values) + 1) * tolerance)
    return float(values[k - 1]) if k else None


def plan():
    x, y = _read_numeric_csv(D / 'development.csv')
    c, cy = _read_numeric_csv(D / 'calibration.csv')
    meta = json.loads((D / 'parameters.json').read_text())
    params = (meta['gamma'], meta['ridge'])
    p, sd = predict(x, y, c, params)
    s = p[:, 0] + CFG['physics_ucb_beta'] * sd[:, 0]
    out = {}
    for name, limit in [('current_scale', CFG['physics_target_jmax']), ('upper_decile', np.quantile(y[:, 0], .9))]:
        positive = cy[:, 0] >= limit
        out[name] = dict(limit_A_cm2=float(limit), positives=int(positive.sum()),
                         cut_A_cm2=cut(s, positive), nominal_miss_fraction=0.10)
    return out


def assess(schedule):
    x, y = _read_numeric_csv(D / 'development.csv')
    q, target = _read_numeric_csv(D / 'prospective.csv')
    cfg = json.loads((D / 'parameters.json').read_text())
    p, sd = predict(x, y, q, (cfg['gamma'], cfg['ridge']))
    s = p[:, 0] + CFG['physics_ucb_beta'] * sd[:, 0]
    metrics = {name: score(target[:, j], p[:, j], sd[:, j], y[:, j].mean(), np.median(y[:, j]))
               for j, name in enumerate(TARGET_COLUMNS)}
    rows = []
    masks = {}
    for name, info in schedule.items():
        hit = target[:, 0] >= info['limit_A_cm2']
        selected = s >= info['cut_A_cm2'] if info['cut_A_cm2'] is not None else np.ones(len(q), bool)
        masks[name] = selected
        metrics[name] = dict(n=len(q), positives=int(hit.sum()), reviews=int(selected.sum()),
                             missed=int((hit & ~selected).sum()), detected=int((hit & selected).sum()),
                             raw_ucb_misses=int((hit & (s < info['limit_A_cm2'])).sum()),
                             raw_ucb_reviews=int((s >= info['limit_A_cm2']).sum()))
    for i in range(len(s)):
        rows.append([f'TST{i+1:03d}', p[i, 0], sd[i, 0], s[i], target[i, 0],
                     p[i, 1], sd[i, 1], target[i, 1], *[int(mask[i]) for mask in masks.values()]])
    return metrics, rows


def priority(mean, spread, schedule):
    # A queue order, never a pass decision.
    ucb = mean[:, 0] + CFG['physics_ucb_beta'] * spread[:, 0]
    threshold = schedule['upper_decile']['cut_A_cm2']
    flag = ucb >= threshold if threshold is not None else np.ones(len(mean), bool)
    return np.lexsort((-ucb, ~flag))


def verified_loss(y):
    values = np.asarray(y, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Complete positive finite-element endpoints required')
    scales = [CFG['physics_target_jmax'], CFG['physics_target_cum_delta_t']]
    return np.logaddexp(0., values / scales - 1.).mean(axis=1)


if __name__ == '__main__':
    schedule = plan()
    results, _ = assess(schedule)
    print(json.dumps(dict(calibration=schedule, prospective=results), indent=2))
