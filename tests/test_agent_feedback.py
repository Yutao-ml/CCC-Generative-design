from pathlib import Path
import csv
import json
import sys
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dmegan_examples import agent_feedback as af
from dmegan_examples import agent_training as at

torch.set_num_threads(4)


def model_and_args():
    x, y = af._read_numeric_csv(ROOT / "data/agent/feedback_soft21.csv")
    return af.FrozenRFFEnsemble(x, y, members=12, features=96, seed=1729), at.parse_args([])


def observation(controller, epoch, risk=0.4, uncertainty=0.1, safe=True, folder=None):
    controller.begin_epoch(epoch, {})
    controller.current_epoch_values = [(risk, 135.0, 0.85, uncertainty)]
    return controller.end_epoch(epoch, dict(curve_health_penalty=0.0 if safe else 1.0,
        w_dist_raw=0.0 if safe else 2.0), folder)


def test_paired_feedback_rows_preserve_the_existing_physical_targets():
    with (ROOT / "data/responses/structure_response.csv").open(encoding="utf-8") as f:
        responses = {r["run_id"]:r for r in csv.DictReader(f)}
    with (ROOT / "data/agent/feedback_soft21.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 300
    for row in rows:
        original = responses[row["run_id"]]
        assert row["feature_schema"] == "soft21-grid100-v1"
        for key in ["Jmax_20ms_A_cm2", "cum_deltaT_Ks"]:
            assert float(row[key]) == float(original[key])


def test_paired_fields_reproduce_every_smooth_feature():
    x, _ = af._read_numeric_csv(ROOT / "data/agent/feedback_soft21.csv")
    values = []
    for path in sorted((ROOT / "data/agent").glob("section_fields_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            fields = torch.from_numpy(data["fields"]).float().reshape(-1, 1, 100, 100)
            with torch.no_grad():
                values.append(af.differentiable_volume_fingerprint(fields).numpy())
    assert np.allclose(np.concatenate(values), x, rtol=0, atol=1e-7)


def test_screening_features_cannot_be_used_as_smooth_training_inputs():
    with pytest.raises(ValueError, match="soft21-grid100-v1"):
        af._read_numeric_csv(ROOT / "data/responses/structure_response.csv")


def test_ensemble_is_frozen_and_preserves_finite_input_gradients():
    model, _ = model_and_args()
    x, _ = af._read_numeric_csv(ROOT / "data/agent/feedback_soft21.csv")
    features = torch.tensor(x[:3], dtype=torch.float32, requires_grad=True)
    mean, sd, members = model(features)
    gradient = torch.autograd.grad(mean.sum(), features)[0]
    assert len(list(model.parameters())) == 0
    assert members.shape == (12, 3, 2)
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert (sd >= 0).all()


def test_tail_loss_uses_channel_units_and_largest_candidate_penalties():
    class SpecifiedResponse(nn.Module):
        def forward(self, x):
            mean = torch.stack([135.0 * x[:,0], 0.85 * x[:,0] * 2], dim=1)
            sd = torch.tensor([13.5, 0.085], dtype=x.dtype).expand_as(mean)
            return mean, sd, mean[None]
    args = at.parse_args([])
    agent = af.EventTriggeredPhysicsFeedback(SpecifiedResponse(), args, torch.device("cpu"))
    agent.gain = 1.0
    images = torch.linspace(0.0, 1.0, 12 * 100 * 100).reshape(12,1,100,100)
    x = af.differentiable_volume_fingerprint(images)
    mean, sd, _ = agent.surrogate(x)
    penalty = F.softplus((mean + 0.75 * sd) / torch.tensor([135.0,0.85]) - 1).mean(dim=1)
    loss, _ = agent.loss(images)
    assert torch.allclose(loss, penalty.max())


def test_section_statistics_are_permutation_invariant():
    with np.load(ROOT / "data/agent/section_fields_01.npz", allow_pickle=False) as data:
        x = torch.from_numpy(data["fields"][:1]).float().reshape(4,1,100,100)
    assert torch.allclose(af.differentiable_volume_fingerprint(x),
        af.differentiable_volume_fingerprint(x[[3,1,0,2]]), atol=1e-7)


def test_high_uncertainty_requests_a_query_and_respects_cooldown(tmp_path):
    model, args = model_and_args()
    controller = af.EventTriggeredPhysicsFeedback(model, args, torch.device("cpu"))
    controller.gain = 0.2
    first = observation(controller, 80, uncertainty=0.5, folder=tmp_path)
    assert first["event"] == "oracle_query" and first["feedback_gain"] < 0.2
    second = observation(controller, 81, uncertainty=0.5, folder=tmp_path)
    assert second["event"] == "uncertainty_hold"
    assert (tmp_path / "physics_oracle_query_queue.csv").is_file()


def test_plateau_gain_is_applied_after_the_control_step(tmp_path):
    model, args = model_and_args()
    controller = af.EventTriggeredPhysicsFeedback(model, args, torch.device("cpu"))
    for epoch in range(80, 91):
        state = observation(controller, epoch, folder=tmp_path)
    assert controller.gain == 0
    controller.begin_epoch(91, {})
    assert controller.gain == 0
    controller.current_epoch_values = [(0.4,135.0,0.85,0.1)]
    state = controller.end_epoch(91, dict(curve_health_penalty=0.0,w_dist_raw=0.0), tmp_path)
    assert state["event"] == "feedback_boost" and state["feedback_gain"] > 0
    controller.begin_epoch(92, {})
    assert controller.gain == state["feedback_gain"]


def test_joint_deterioration_requests_checkpoint_protection(tmp_path):
    model, args = model_and_args()
    controller = af.EventTriggeredPhysicsFeedback(model, args, torch.device("cpu"))
    first = observation(controller, 80, risk=0.2, folder=tmp_path)
    assert first["save_safe_checkpoint"]
    controller.gain = 0.2
    second = observation(controller, 81, risk=0.5, safe=False, folder=tmp_path)
    assert second["rollback_requested"] and second["event"] == "rollback"


def test_training_and_inference_share_the_published_generator_architecture():
    from dmegan_examples.inference import load_generator
    generator, config = load_generator(ROOT)
    training_generator = at.Generator(**config["generator"])
    training_generator.load_state_dict(generator.state_dict(), strict=True)
    assert sum(p.numel() for p in training_generator.parameters()) == 11_881_726


@pytest.mark.parametrize("n", [2, 5])
def test_incomplete_section_sets_are_rejected(n):
    with pytest.raises(ValueError, match="complete groups of four"):
        af.differentiable_volume_fingerprint(torch.ones(n, 1, 100, 100))


def test_corrupted_target_and_duplicate_id_are_rejected(tmp_path):
    import shutil

    data = tmp_path / "data"
    (data / "agent").mkdir(parents=True)
    shutil.copytree(ROOT / "data/responses", data / "responses")
    table = data / "agent/feedback_soft21.csv"
    with (ROOT / "data/agent/feedback_soft21.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["Jmax_20ms_A_cm2"] = str(2 * float(rows[0]["Jmax_20ms_A_cm2"]))
    for problem in ["Feedback targets differ", "Duplicate or blank"]:
        with table.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with pytest.raises(ValueError, match=problem):
            af._read_numeric_csv(table)
        rows[0]["run_id"] = rows[1]["run_id"]


def test_unavailable_trend_is_missing_in_both_log_formats(tmp_path):
    model, args = model_and_args()
    controller = af.EventTriggeredPhysicsFeedback(model, args, torch.device("cpu"))
    observation(controller, 1, folder=tmp_path)
    state = json.loads((tmp_path / "physics_feedback_state.json").read_text("utf-8"))
    with (tmp_path / "physics_feedback_log.csv").open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert state["relative_improvement_window"] is None
    assert row["relative_improvement_window"] == ""


@pytest.mark.parametrize("n,k", [(1, 1), (3, 1), (10, 1), (11, 2), (30, 3), (60, 6)])
def test_tail_uses_assembly_count(n, k):
    assert af.tail_size(n, 0.90) == k


def test_out_of_fold_fit_never_uses_held_out_targets():
    sys.path.insert(0, str(ROOT / "scripts"))
    from validate_surrogate import fit

    x, y = af._read_numeric_csv(ROOT / "data/agent/feedback_soft21.csv")
    cfg = json.loads((ROOT / "configs/agent_training.json").read_text("utf-8"))["parameters"]
    train, test = np.arange(200), np.arange(200, 300)
    original, spread = fit(x, y, train, test, cfg)
    changed = y.copy()
    changed[test] *= 3
    prediction, new_spread = fit(x, changed, train, test, cfg)
    np.testing.assert_array_equal(prediction, original)
    np.testing.assert_array_equal(new_spread, spread)
    with pytest.raises(ValueError, match="overlap"):
        fit(x, y, train, train[:10], cfg)


def test_tail_comparison_has_explicit_batch_sizes():
    sys.path.insert(0, str(ROOT / "scripts"))
    from validate_surrogate import tail_diagnostic

    cfg = json.loads((ROOT / "configs/agent_training.json").read_text("utf-8"))["parameters"]
    y = np.arange(1., 121.).reshape(60, 2)
    results = tail_diagnostic(y, y, np.zeros_like(y), cfg, [np.arange(60)], 1)
    assert results["3"]["mean_tail"] == results["3"]["mean_maximum"]
    assert results["30"]["k"] == 3
    assert results["30"]["mean_tail"] < results["30"]["mean_maximum"]
    assert results["30"]["mean_tail_overlap"] == 1


def test_selection_budget_and_target_isolation():
    sys.path.insert(0, str(ROOT / "scripts"))
    from validate_surrogate import held_out_decisions

    cfg = json.loads((ROOT / "configs/agent_training.json").read_text("utf-8"))["parameters"]
    y = np.arange(1., 81.).reshape(40, 2)
    folds = [np.arange(20), np.arange(20, 40)]
    keys = [str(i) for i in range(40)]
    a, rows = held_out_decisions(y, y, np.zeros_like(y), cfg, folds, keys)
    _, reversed_labels = held_out_decisions(y[::-1], y, np.zeros_like(y), cfg, folds, keys)
    assert a["fold_mean"]["both_with_spread"]["lowest_decile_recall"] == 1
    for i in range(len(y)):
        for key in rows[i]:
            if key != "realized_joint_penalty":
                assert rows[i][key] == reversed_labels[i][key]
    for split in folds:
        for rule in a["fold_mean"]:
            assert sum(rows[i]["selected_low_" + rule] for i in split) == 2
            assert sum(rows[i]["selected_high_" + rule] for i in split) == 2


def test_peak_error_share_uses_all_observations():
    sys.path.insert(0, str(ROOT / "scripts"))
    from validate_surrogate import peak_influence

    y = np.array([1., 3., 4., 10.])
    p = np.array([2., 3., 4., 7.])
    info = peak_influence(["a", "b", "c", "d"], y, p, p*0,
                          [np.array([0, 3]), np.array([1, 2])])
    assert info["run_id"] == "d"
    assert info["largest_training_response"] == 4.
    assert info["share_of_total_squared_error"] == pytest.approx(0.9)
    np.testing.assert_array_equal(y, [1., 3., 4., 10.])


def test_test_set_margins_do_not_affect_training_scaling():
    sys.path.insert(0, str(ROOT / "scripts"))
    from validate_surrogate import fit

    x, y = af._read_numeric_csv(ROOT / "data/agent/feedback_soft21.csv")
    cfg = json.loads((ROOT / "configs/agent_training.json").read_text("utf-8"))["parameters"]
    train, test = np.arange(200), np.arange(200, 300)
    first, spread = fit(x, y, train, test, cfg)
    changed_x = x.copy()
    changed_x[test[1:]] += 500
    second, second_spread = fit(changed_x, y, train, test, cfg)
    np.testing.assert_allclose(first[0], second[0], rtol=1e-6)
    np.testing.assert_allclose(spread[0], second_spread[0], rtol=1e-6)
