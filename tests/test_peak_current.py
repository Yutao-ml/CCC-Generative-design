"""Cross-check the peak-current replay and the interpretation of its ranked subsets."""
import csv
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import peak_current as pc
import peak_plot


def test_stable_ranking_and_different_review_budgets():
    np.testing.assert_array_equal(pc.rank([4, 6, 6, 2]), [3, 1, 2, 4])
    y = np.column_stack([np.arange(1, 102, dtype=float)] * 2)
    p = y.copy()
    p[100, 0] = 92.5
    m = pc.summarize(y, p)
    assert (m["top1_n"], m["top10_n"]) == (2, 11)
    assert m["top1_hits"] == 1
    assert m["top1_in_predicted_top10"] == 2
    assert m["top1_underpredicted"] == 1
    assert m["top1_MAE_A_cm2"] == pytest.approx(4.25)
    assert m["R2_I"] == pytest.approx(1.0)
    p[0, 0] = np.nan
    with pytest.raises(ValueError):
        pc.summarize(y, p)


@pytest.mark.parametrize("group,hits,found,lower", [("S", 11, 17, 1398), ("T", 10, 14, 1386)])
def test_extremes_against_raw_prediction_order(group, hits, found, lower):
    with (pc.HERE / "case_ranks.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["group"] == group]
    assert [r["id"] for r in rows] == [f"{group}{i:04d}" for i in range(1, 2049)]

    def col(k):
        return np.array([float(r[k]) for r in rows])

    fe = col("FE_J_A_cm2")
    pred = col(pc.CONTROL + "_J_A_cm2")
    control = col("tuned5060_J_A_cm2")
    by_fe = sorted(range(len(rows)), key=fe.__getitem__, reverse=True)
    by_pred = sorted(range(len(rows)), key=pred.__getitem__, reverse=True)
    assert len(set(by_fe[:21]) & set(by_pred[:21])) == hits
    assert len(set(by_fe[:21]) & set(by_pred[:205])) == found
    assert np.count_nonzero(abs(fe - pred) < abs(fe - control)) == lower
    np.testing.assert_array_equal(col(pc.CONTROL + "_rank")[by_pred], np.arange(1, 2049))


def test_plot_keeps_all_cases():
    svg = peak_plot.render()
    assert svg == peak_plot.OUT.read_text(encoding="utf8")
    points = ET.fromstring(svg).findall(".//{*}circle")
    assert len([p for p in points if p.get("r") != "5"]) == 4096
