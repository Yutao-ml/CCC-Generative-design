"""Local FE direction check for the original 21-input feedback configuration."""
import argparse
from pathlib import Path
import hashlib
import csv
import numpy as np
import torch

from validate_holdout import inputs, responses
from validate_surrogate import ROOT, load_data, read_csv
from train_agent import make_args
from dmegan_examples.agent_feedback import EventTriggeredPhysicsFeedback
from verify_cohort_s import observed, read_csv as table, HISTORY

DATA = ROOT / 'data/directions'


def selections(refit=False):
    """Select with model inputs only. Keep the 20 consecutive triples intact."""
    torch.set_num_threads(1)
    load_data(ROOT)
    ids, _ = inputs(ROOT)
    args = make_args(ROOT / 'configs/agent_training.json', ROOT / 'results' / 'probe_internal_unused', 'cpu')
    feedback = EventTriggeredPhysicsFeedback.from_args(args, torch.device('cpu'))
    if refit:
        new_args = make_args(ROOT / 'configs/agent_refit.json', ROOT / 'results' / 'probe_internal_unused', 'cpu')
        alternative = EventTriggeredPhysicsFeedback.from_args(new_args, torch.device('cpu'))
        alternative.gain = 1.
    feedback.gain = 1.0  # factor out the positive scalar for a unit direction
    with np.load(ROOT / 'data/validation/holdout_inputs.npz', allow_pickle=False) as f:
        stacks = f['intensity_millionths'][f['level_index']] / 1e6
    cases, mapping = {}, []
    for batch, group in enumerate(stacks.reshape(20, 3, 4, 100, 100), 1):
        x = torch.tensor(group.reshape(-1, 1, 100, 100), dtype=torch.float32, requires_grad=True)
        loss, _ = feedback.loss(x)
        g = torch.autograd.grad(loss, x)[0].detach().numpy().reshape(group.shape).astype(float)
        active = np.flatnonzero(np.any(g != 0, axis=(1, 2, 3)))
        if len(active) != 1 or not np.isfinite(g).all():
            raise ValueError("Expected one finite active gradient")
        j = int(active[0])
        base = group[j]
        # Keep the historical active stack fixed to isolate the change in direction.
        vector = g[j]
        method = feedback
        if refit:
            method = alternative
            z = torch.tensor(base[:,None], dtype=torch.float32, requires_grad=True)
            value, _ = method.loss(z)
            vector = torch.autograd.grad(value, z)[0][:,0].double().numpy()
        norm = np.sqrt(np.mean(vector**2))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid feedback direction")
        delta = np.clip(vector * (0.005 / norm), -.02, .02)
        src = ids[(batch-1)*3+j]
        for key, sign in [('M', -1), ('P', 1)] + ([('C', 0)] if not refit and batch in (1, 20) else []):
            name = ('R' if refit else '') + f'{key}{batch:02}'
            field = np.round(np.clip(base + sign * delta, 0., 1.), 6)
            cases[name] = field
            with torch.no_grad():
                v, diag = method.loss(torch.as_tensor(field, dtype=torch.float32).reshape(4, 1, 100, 100))
            mapping.append(dict(id=name, source=src, batch=batch, sign=sign,
                                rms=float(np.mean((field - base)**2)**.5),
                                input_sha256=hashlib.sha256(np.rint(field*1e6).astype('<i4').tobytes()).hexdigest(),
                                prediction=float(v), predicted_J=float(diag['jmax']),
                                predicted_I=float(diag['cum_delta_t'])))
    return cases, mapping


def export(cases, out):
    """Each grid is listed in y-major order in micrometres."""
    out = out.resolve()
    if out.is_relative_to(ROOT / 'data') or ',' in str(out):
        raise ValueError('Use a new path outside data without commas')
    out.mkdir(parents=True, exist_ok=False)
    grid = np.linspace(0., 60., 100)
    with (out / 'cases.csv').open('w', encoding='utf8', newline='') as f:
        for name, stack in cases.items():
            paths = []
            for section, field in enumerate(stack, 1):
                path = out / f'{name}_{section}.txt'
                with path.open('w', encoding='ascii', newline='\n') as target:
                    target.write('% Carbon field\n% x [um] y [um] intensity\n')
                    for yi, y in enumerate(grid):
                        for xi, x in enumerate(grid):
                            target.write(f'{x:.3f}\t{y:.3f}\t{field[yi,xi]:.6f}\n')
                paths.append(str(path))
            f.write(','.join([name, *paths])+'\n')


def compare(records, history):
    ids = [r['id'] for r in records]
    y = observed(table(history, HISTORY)[1], ids)
    truth = responses(ROOT, [f'NEW_{i:03}' for i in range(1,61)])
    for rec, (j, i) in zip(records, y, strict=True):
        if rec['sign'] == 0:
            np.testing.assert_allclose([j, i], truth[int(rec['source'][4:])-1], rtol=1e-5, atol=1e-6)
        rec.update(J_FE_A_cm2=float(j), I_FE_K_s=float(i),
                   FE_penalty=float(np.logaddexp(0., np.array([j/135, i/.85])-1).mean()))
    pairs = [r for r in records if r['sign']]
    for key in ['prediction', 'FE_penalty', 'J_FE_A_cm2', 'I_FE_K_s']:
        d = np.array([r[key] for r in pairs],float).reshape(-1,2)
        diff = d[:,0] - d[:,1]
        n, wins = len(diff), int(sum(diff < 0))
        print(key, 'downhill lower', wins, '/', n, 'mean change', np.mean(diff),
              'median change', np.median(diff), 'ties', int(sum(diff==0)))
    return records


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fields', type=Path, help='Export solver inputs in a new folder')
    cli.add_argument('--table', type=Path, help='Write the calculations to a new CSV file')
    cli.add_argument('--refit', action='store_true', help='Recheck the same fields with the historical refit')
    opts = cli.parse_args()
    prefix = 'refit_' if opts.refit else ''
    cases, rows = selections(opts.refit)
    if opts.fields:
        export(cases, opts.fields)
    else:
        calc = compare(rows, DATA / (prefix+'history.csv'))
        if opts.table:
            with opts.table.open('x', encoding='utf8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(calc[0]), lineterminator='\n')
                writer.writeheader()
                writer.writerows(calc)
        else:
            for before, after in zip(read_csv(DATA / (prefix+'paired.csv')), calc, strict=True):
                for name, value in after.items():
                    if isinstance(value, float):
                        np.testing.assert_allclose(float(before[name]), value, atol=1e-5, rtol=2e-5)
                    elif before[name] != str(value):
                        raise ValueError(f"Case mismatch in {name}")
