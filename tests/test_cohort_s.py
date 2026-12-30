"""Checks on array order, FE response definitions and candidate identity."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_cohort_s import audit, observed, metrics, FITS


def test_time_grid_and_units():
    rows = [[key, 10 * i, 20 + scale * i, 20, scale * i, 0, scale * (i + 1)]
            for key, scale in (("x", 1), ("y", 2)) for i in range(6)]
    np.testing.assert_allclose(observed(rows, ["x", "y"]), [[3, .125], [6, .25]])
    with pytest.raises(ValueError):
        observed(rows[:-1], ["x", "y"])
    with pytest.raises(ValueError):
        observed(rows, ["y", "x"])
    rows[2][1] = 30
    with pytest.raises(ValueError):
        observed(rows, ["x", "y"])


def test_uncensored_errors():
    y = np.array([[1., 1.], [2., 2.], [3., 3.]])
    q = y.copy()
    q[0] = [-1., 0.]
    result = metrics(y, q)
    assert result["r2_J"] == pytest.approx(-1)
    assert result["r2_I"] == pytest.approx(0.5)
    assert result["nonpositive_J"] == result["nonpositive_I"] == 1
    with pytest.raises(ValueError):
        metrics(y, q[:2])


def test_s_records():
    records = audit()
    assert tuple(records) == FITS
    assert FITS[0] == "adjacent71"
    assert all(v["largest_J_row"] == 312 for v in records.values())
