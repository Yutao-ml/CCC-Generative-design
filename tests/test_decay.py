"""Characterize the observed regimen and protect optional comparator behavior."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import decay_audit as audit
import paired_training as paired


def test_observed_windows_and_next_weight_alignment():
    products = audit.tables()
    audit.check(audit.DATA / "decay", products)
    gains = products["applied_gains.csv"]
    assert len(gains) == 48
    different = [(r["seed"], r["window"]) for r in gains if not r["same_weight"]]
    assert different == [(6103, 286)]
    assert gains[-2]["adaptive_end_event"] == "feedback_boost"
    assert gains[-1]["applied_A"] == gains[-2]["next_A"]
    assert gains[-1]["scheduled_D"] == pytest.approx(.08 * .985**15)
    assert all(r["applied_A"] == r["scheduled_D"] == 0 for r in gains[::16])
    outcomes = products["paired_outcomes.csv"]
    assert {r["arm"] for r in outcomes} == set("BZFA")
    assert sum(r["n"] for r in outcomes if r["seed"] != "all") == 192
    history = products["historical_queries.csv"]
    assert [r["evaluations"] for r in history if r["lower_rank"] == "adaptive"] == ["45", "50", "55"]
    assert [r["replay_epoch"] for r in history[-2:]] == ["300", "300"]
    branch = products["branch_pairs.csv"]
    assert len(branch) == 16
    assert all(r["A_id"][2:] == r["D_id"][2:] for r in branch)
    assert all(r["A_loss"] - r["D_loss"] == pytest.approx(r["A_minus_D"]) for r in branch)


def test_schedule_does_not_use_state_or_restore_checkpoints(tmp_path):
    records = audit.read(audit.DATA / "paired/controller_windows.csv")
    rows = [r.copy() for r in records if r["branch"] == "A3"]
    control = audit.replay(rows, tmp_path / "original", decay_only=True)
    for r in rows[1:]:
        r.update(epistemic_uncertainty="1.0", curve_health_penalty="1.0",
                 surrogate_risk_ucb="12.0")
    assert audit.replay(rows, tmp_path / "perturbed", decay_only=True) == control
    assert not (tmp_path / "perturbed/physics_oracle_query_queue.csv").exists()
    with pytest.raises(ValueError, match="Decision mismatch"):
        audit.replay(rows, tmp_path / "adaptive")


def test_arm_selection_without_training(monkeypatch, tmp_path):
    monkeypatch.setattr(paired.agent_training, "train", lambda args: {"final_generator": args})
    for key in "AZFD":
        args = paired.branch(tmp_path / key, key, 6103, None,
                             {"gamma": .001, "ridge": .1}, "cpu", False)
        assert args.decay_only == (key == "D")
        assert args.constant_weight == {"F": .08, "Z": 0.}.get(key)
        assert (args.control_batches, args.epochs) == (4, 286)
        assert args.physics_feedback_database.name == "development.csv"
