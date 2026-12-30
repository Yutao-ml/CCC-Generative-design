"""Refit all five S regressors from archived descriptors and verify each prediction."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dmegan_examples.agent_feedback import FrozenRFFEnsemble

FOLDER = ROOT / "data" / "cohort_s"


def matrices(a, part):
    """Restore the original design matrices from shared columns."""
    n = 5060 if part == "train" else 2048
    n_old = 4036 if part == "train" else n
    n_dir = 625 if part == "train" else n
    n_orig = 300 if part == "train" else n
    x = a[part + "_x"]
    cols = a[part + "_matched"]
    old = a[part + "_previous"]
    extra = a[part + "_directional"]
    for block, shape in [(x, (n, 71)), (cols, (n, 4)), (old, (n_old, 6)), (extra, (n_dir, 16))]:
        if block.shape != shape or block.dtype != np.float64 or not np.isfinite(block).all():
            raise ValueError(f"Invalid {part} descriptor block")
    matched = x.copy()
    matched[:, 56:60] = cols
    previous = matched[:n_old].copy()
    previous[:, 65:71] = old
    directional = np.column_stack((x[:n_dir, :56], extra))
    return dict(adjacent71=x, matched_revised71=matched, revised71=previous,
                directional72=directional, original21=x[:n_orig, :21].copy())


@torch.no_grad()
def replay(folder=FOLDER):
    torch.set_num_threads(1)
    with np.load(folder / "fit_inputs.npz", allow_pickle=False) as a:
        train, test = matrices(a, "train"), matrices(a, "test")
        y = a["train_y"]
        ids, hashes = a["ids"].tolist(), a["fields_sha256"].tolist()
    if y.shape != (5060, 2) or y.dtype != np.float64 or not np.isfinite(y).all():
        raise ValueError("Invalid training response table")
    with (folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if (ids != [f"S{i:04}" for i in range(1, 2049)] or len(set(hashes)) != 2048
            or ids != [row["id"] for row in rows] or hashes != [row["fields_sha256"] for row in rows]):
        raise ValueError("Cohort S ID order or input digest mismatch")
    for tag, x in train.items():
        gamma, ridge = (1e-7, 5e-5) if x.shape[1] == 71 else (0.001, 0.1)
        fit = FrozenRFFEnsemble(x, y[:len(x)], members=12, features=96,
                                gamma=gamma, ridge=ridge, seed=2646).eval()
        pred = fit(torch.as_tensor(test[tag], dtype=torch.float32))[0].double().numpy()
        expected = np.array([[float(r[tag + suffix]) for suffix in ("_J_A_cm2", "_I_K_s")]
                             for r in rows])
        if not np.isfinite(pred).all() or not np.isfinite(expected).all():
            raise ValueError(f"Invalid predictions for {tag}")
        np.testing.assert_allclose(pred, expected, atol=.012, rtol=2e-4, err_msg=tag)
        err_j, err_i = np.max(abs(pred - expected), axis=0)
        print(f"{tag} (fit n={len(x)}): maximum absolute deviations "
              f"{err_j:.7g} A/cm^2, {err_i:.7g} K s")
    print("All five fits reproduced for 2,048 stacks.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=FOLDER)
    replay(ap.parse_args().folder)
