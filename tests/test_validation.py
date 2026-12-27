"""Regression tests for study arithmetic, held-out predictions and controller startup."""
from pathlib import Path
import json
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import validate_surrogate as cv
from audit_evidence import audit
from validate_holdout import run
from train_agent import make_args
from dmegan_examples.agent_feedback import EventTriggeredPhysicsFeedback


def test_paired_support_and_integrals():
    result = audit(ROOT)
    assert len(result["compression"]["original_support"]["nonpositive_shortening"]) == 35
    paired = result["compression"]["original_support"]
    assert paired["positive_shortening_candidates"] == 265
    assert paired["at_least_CM_among_positive"] == 149
    assert paired["nonpositive_and_large_magnitude"] == 21
    assert paired["paired_CM_GPa"] == pytest.approx(31.76948, abs=1e-5)
    assert result["replay"]["repeated_epochs"] == [300]
    assert [round(result["fine_fields"][k]["surface_peak_C_by_ms"]["35"])
            for k in ("REF", "ET")] == [304, 203]
    alt = result["compression"]["fixed_support"]
    assert alt["candidates"] == 300 and alt["both"] == 0 and alt["modulus_pass"] == 206
    assert alt["max_nominal_strain"] < 0.005
    assert alt["ET_GPa"] > alt["reference_GPa"]
    reductions = result["fine_fields"]["percent_decrease_from_REF"]
    assert [round(reductions[k], 1) for k in
            ("tail_mean_A_cm2", "count_above_50", "pooled_temperature_sd_K")] == [57.6, 93.4, 79.9]
    assert reductions["input_energy_uJ"] == pytest.approx(27.93568, abs=1e-4)
    a, b = [result["replay"][key] for key in ("adaptive", "fixed")]
    assert a["final_rank"] == b["final_rank"]
    assert (a["first_final_rank_budget"], b["first_final_rank_budget"]) == (45, 60)


def test_new_holdout_has_no_development_sections(tmp_path):
    report = run(ROOT, tmp_path / "new")
    assert (report["development"], report["new"], report["repeated_controls"]) == (300, 60, 3)
    assert set(report["paired_mae_decrease"]) == set(cv.TARGETS)
    saved = cv.read_csv(ROOT / "data/validation/holdout_predictions.csv")
    computed = cv.read_csv(tmp_path / "new/predictions.csv")
    assert len(computed) == len(saved) == 60
    for a, b in zip(saved, computed, strict=True):
        assert a.keys() == b.keys()
        for key in a:
            if key == "record_id" or key.endswith("_selected"):
                assert a[key] == b[key]
            else:
                assert float(b[key]) == pytest.approx(float(a[key]), rel=2e-5, abs=1e-5)
    for label in ("original", "refit"):
        assert report[label]["selection"]["both_with_spread"]["selected_count"] == 6
        assert all(np.isfinite(report[label][k]["r2"]) for k in cv.TARGETS)


def test_tuning_never_sees_outer_test_pairs():
    cfg = json.loads((ROOT / "configs/agent_training.json").read_text("utf8"))["parameters"]
    rng = np.random.default_rng(1729)
    x = rng.normal(size=(28, 21))
    y = np.exp(rng.normal(size=(28, 2)))
    train, test = np.arange(20), np.arange(20, 28)
    a, spread, choice = cv.tune(x, y, train, test, cfg, 3000)
    y[test] = np.nan
    b, spread2, choice2 = cv.tune(x, y, train, test, cfg, 3000)
    assert choice == choice2
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(spread, spread2)
    with pytest.raises(ValueError, match="overlap"):
        cv.tune(x, y, train, train, cfg, 3000)


def test_refit_control_decision_and_differentiable_update(tmp_path):
    args = make_args(ROOT / "configs/agent_refit.json", tmp_path / "new_run", "cpu", False)
    args.initialize_feedback_gain = True
    ctrl = EventTriggeredPhysicsFeedback.from_args(args, torch.device("cpu"))
    assert ctrl.surrogate.rff_w.shape == (12, 21, 96)
    epoch = args.physics_feedback_min_epoch
    ctrl.begin_epoch(epoch, {})
    assert ctrl.gain == 0
    ctrl.current_epoch_values = [(1., 100., 2., 0.5)]
    obs = ctrl.end_epoch(epoch, {"curve_health_penalty": 0., "w_dist_raw": 0.}, tmp_path)
    assert obs["event"] == "oracle_query"
    assert obs["feedback_gain"] == pytest.approx(0.04)
    ctrl.begin_epoch(epoch+1, {})
    with np.load(ROOT / "data/agent/section_fields_01.npz", allow_pickle=False) as fields:
        x = torch.from_numpy(fields["fields"][:3]).float().reshape(12, 1, 100, 100).requires_grad_(True)
    loss, state = ctrl.loss(x)
    assert loss > 0 and state["tail_count"] == 1
    gradient = torch.autograd.grad(loss, x)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert all(not b.requires_grad for b in ctrl.surrogate.buffers())
