"""Recalculate the 14 morphology statistics and the 28 spatial comparisons."""
from pathlib import Path
from io import BytesIO
import csv
import sys
import numpy as np
from PIL import Image
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
from skimage.filters import threshold_otsu
from skimage.transform import resize
from image_store import image_bytes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from dmegan_examples.morphology import microstructure_stats_single
from dmegan_examples.analysis import load_carbon_field


def curves(b):
    with Image.open(BytesIO(b)) as im:
        a = np.asarray(im, dtype=np.float32)
    if a.ndim == 3:
        a = a[:, :, :3].max(2)
    if a.max() > 1:
        a /= 255.
    if a.shape != (512, 512):
        a = resize(a, (512, 512), order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)
    mask = a >= max(.08, float(threshold_otsu(a)))
    out = {}
    for k in (16, 32, 64, 128):
        fractions = mask.reshape(512//k, k, 512//k, k).mean(axis=(1, 3))
        h = np.histogram(fractions, np.linspace(0., 1., 41))[0]
        out[f'lvf_block{k}'] = h / h.sum()
    for phase, field in [('carbon', mask), ('matrix', ~mask)]:
        # Sentinel columns prevent chords from crossing a row boundary.
        runs = np.diff(np.flatnonzero(np.diff(np.pad(
            np.concatenate([field, field.T]), ((0, 0), (1, 1))).ravel())).reshape(-1, 2), axis=1).ravel()
        h = np.histogram(runs, [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 10000])[0]
        out['chord_' + phase] = h / max(h.sum(), 1)
        out['lineal_' + phase] = np.array([np.maximum(0, runs + 1 - k).sum() / (1024 * (513 - k))
                                           for k in (1, 2, 4, 8, 16, 32, 64, 128)])
    return out


def compare(a, b, x, key):
    scores = [np.abs(a - b).mean(), np.sqrt(np.mean((a-b)**2))]
    if not key.startswith('lineal'):
        scores.extend([jensenshannon(a+1e-12, b+1e-12, base=2.)**2, wasserstein_distance(x, x, a, b)])
    return np.array(scores)


def main():
    d = ROOT / 'data/epoch270'
    with (d / 'spatial_curves.csv').open() as f:
        records = list(csv.DictReader(f))
    with (d / 'descriptor_means.csv').open() as f:
        means = list(csv.DictReader(f))
    with (ROOT / 'data/image_index.csv').open() as f:
        images = list(csv.DictReader(f))
    observed = {}
    for group in ('characterization', 'dmegan'):
        stats, rows = [], []
        for item in images:
            if item['group'] != group:
                continue
            b = image_bytes(ROOT, item)
            raw = microstructure_stats_single(load_carbon_field(BytesIO(b)))
            stats.append([raw[r['descriptor']] for r in means])
            rows.append(curves(b))
        observed[group] = {k: np.mean([v[k] for v in rows], axis=0) for k in rows[0]}
        col = 'reference' if group == 'characterization' else 'epoch270_png'
        np.testing.assert_allclose(np.mean(stats, axis=0), [float(r[col]) for r in means], atol=1e-6, rtol=1e-6)
    x, g, png = [np.array([float(r[c]) for r in means]) for c in ('reference','epoch270_before_png','epoch270_png')]
    for key, y in [('logged float', g), ('PNG', png)]:
        error = np.minimum(2., np.abs(y-x)/(x+1e-6)).mean()
        print(key, 'aggregate error', error, 'reduction (%)', 100*(1-error/.08050144))
    delta = []
    for k, y in observed['dmegan'].items():
        part = [r for r in records if r['feature'] == k]
        axis, baseline, ref, logged = [np.array([float(r[c]) for r in part])
                                       for c in ('axis_value', 'baseline', 'reference', 'epoch270')]
        a = observed['characterization'][k]
        np.testing.assert_allclose(y, logged, rtol=0, atol=1e-10)
        np.testing.assert_allclose(a, ref, rtol=0, atol=1e-10)
        print(k, 'max abs deviations (ref, generated)', abs(a-ref).max(), abs(y-logged).max())
        delta.extend(compare(a,y,axis,k) - compare(a,baseline,axis,k))
    print('Lower discrepancy than archived baseline curves:', int((np.asarray(delta)<0).sum()), '/', len(delta))


if __name__ == '__main__':
    main()
