"""Independent checks of the historical screening records and signed displacement workflow."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_face_displacements import evaluate


def test_common_translation_and_case_separation():
    roles = {"A": "candidate", "CM": "modulus_reference"}
    rows = [dict(record_id=k, pressure_Pa=1e6, support_id="fixture", length_um=60,
                 loaded_ux_um=-0.08, opposite_ux_um=-0.05) for k in roles]
    pair, report = evaluate(rows, roles)
    assert report["reference_GPa"] == pytest.approx(2.0)
    assert report["modulus_pass"] == 1
    assert pair[0]["shortening_um"] == pytest.approx(0.03)
    for row in rows:
        row["loaded_ux_um"] += 0.12
        row["opposite_ux_um"] += 0.12
    assert evaluate(rows, roles)[1]["reference_GPa"] == pytest.approx(2.0)
    for key, value in (("pressure_Pa", 100), ("length_um", 61), ("support_id", "clamped"),
                       ("loaded_ux_um", 0.3), ("record_id", "CM"), ("opposite_ux_um", float("nan"))):
        with pytest.raises(ValueError):
            evaluate([dict(rows[0], **{key: value}), rows[1]], roles)
    with pytest.raises(ValueError):
        evaluate(rows[:1], roles)


def test_all_peaks_and_exposure_points_are_shown(tmp_path):
    from audit_screening import calculate, render_full_range
    report, records = calculate(ROOT)
    path = tmp_path / "plot.svg"
    render_full_range(records, report["criteria"], path)
    names = [e.text.split()[0] for e in ET.parse(path).findall(".//{*}circle/{*}title")]
    assert len(names) == 600
    assert all(names.count(r["record_id"]) == 2 for r in records)
    assert set(report["peak_above_800_A_cm2"]) == {"SYS_094"}
    assert report["peak_and_peak_heating_below_ET"] == 44
    assert report["minimum_range_integral_to_ET"] == pytest.approx(1.19289461)
