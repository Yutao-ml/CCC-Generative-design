"""Check the applied feedback schedules and paired finite-element outcomes on CPU."""
import argparse
import csv
import json
import hashlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from train_agent import ROOT, make_args
from compare_policies import analyze
from queue_review import verified_loss
from dmegan_examples.agent_feedback import EventTriggeredPhysicsFeedback


DATA = ROOT / "data"
EPOCHS = range(271, 287)


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def replay(rows, scratch, decay_only=False):
    """Replay the end-of-window decisions from sufficient statistics, without training."""
    if [int(r["epoch"]) for r in rows] != list(EPOCHS):
        raise ValueError("Expected all 16 windows in temporal order")
    args = make_args(ROOT / "configs/agent_training.json", scratch, "cpu")
    args.initialize_feedback_gain = True
    args.physics_feedback_min_epoch = EPOCHS.start
    args.decay_only = decay_only
    scratch.mkdir(exist_ok=True)
    # No forward pass is needed. The feedback decision uses the four recorded means.
    controller = EventTriggeredPhysicsFeedback(torch.nn.Identity(), args, torch.device("cpu"))
    gains = []
    for epoch, row in zip(EPOCHS, rows, strict=True):
        controller.begin_epoch(epoch, {})
        applied = controller.gain
        controller.current_epoch_values = [tuple(float(row[k]) for k in (
            "surrogate_risk_ucb", "predicted_Jmax_Acm2",
            "predicted_cum_deltaT_Ks", "epistemic_uncertainty"))]
        stats = dict(curve_health_penalty=float(row["curve_health_penalty"]),
                     w_dist_raw=float(row["abs_wasserstein_distance"]))
        decision = controller.end_epoch(epoch, stats, scratch)
        if decay_only:
            expected = args.physics_feedback_initial_gain * args.physics_feedback_decay ** (epoch - 270)
            event = "decay_only"
        else:
            expected = float(row["feedback_gain"])
            event = row["event"]
        if (event != decision["event"] or decision["rollback_requested"]
                or not math.isclose(expected, controller.gain, rel_tol=1e-12, abs_tol=1e-14)):
            raise ValueError(f"Decision mismatch in {row['branch']} at window {epoch}")
        gains.append((applied, controller.gain))
    return gains


def schedules():
    rows = read(DATA / "paired/controller_windows.csv")
    result = []
    with TemporaryDirectory() as temp:
        for i in range(1, 4):
            branch = f"A{i}"
            subset = [r for r in rows if r["branch"] == branch]
            a = replay(subset, Path(temp) / branch)
            d = replay(subset, Path(temp) / f"D{i}", decay_only=True)
            for row, (used, nxt), (clock, following) in zip(subset, a, d, strict=True):
                result.append(dict(seed=6100+i, window=int(row["epoch"]),
                                   adaptive_end_event=row["event"],
                                   applied_A=used, scheduled_D=clock,
                                   same_weight=int(math.isclose(used, clock, rel_tol=1e-12)),
                                   next_A=nxt, next_D=following))
    return result


def parts(pair):
    """Return the two half-weighted FE penalties for every assembly."""
    return .5 * np.logaddexp(0., pair[:, :2] / [135., .85] - 1.)


def outcomes():
    """Recompute endpoints from six observations on each of the 192 assemblies."""
    _, rows = analyze()
    table = []
    for seed in (6101, 6102, 6103, "all"):
        endpoints = {}
        for arm in "BZFA":
            subset = [row for row in rows if row[0][0] == arm and
                      (seed == "all" or row[1] == seed)]
            endpoints[arm] = np.array([r[6:9] for r in subset])
        for arm, values in endpoints.items():
            j, thermal, loss = values.T
            diff = endpoints["A"][:, 2] - loss
            contributions = parts(endpoints["A"]) - parts(values)
            np.testing.assert_allclose(contributions.sum(axis=1), diff, atol=1e-12)
            table.append(dict(seed=seed, arm=arm, n=len(loss),
                              mean_J_A_cm2=j.mean(), mean_I_K_s=thermal.mean(),
                              mean_loss=loss.mean(), q90_loss=np.quantile(loss, .90),
                              max_loss=loss.max(), max_J_A_cm2=j.max(),
                              current_term_A_minus_arm=contributions[:, 0].mean(),
                              thermal_term_A_minus_arm=contributions[:, 1].mean(),
                              mean_A_minus_arm=diff.mean(), A_lower_count=int(sum(diff < 0))))
    return table


def historical():
    """Align the historical budget and event records by evaluation count."""
    budgets = read(DATA / "validation/replay_budgets.csv")
    events = read(DATA / "validation/replay_events.csv")
    if ([int(r["evaluations"]) for r in budgets] != list(range(20, 101, 5)) or
            [r["evaluations"] for r in events] != [r["evaluations"] for r in budgets[1:]]):
        raise ValueError("Incomplete historical budget series")
    result = []
    for i, row in enumerate(budgets):
        event = events[i-1] if i else {}
        fixed, adaptive = float(row["fixed_best"]), float(row["adaptive_best"])
        result.append(dict(**row, replay_epoch=event.get("replay_epoch", ""),
                           event=event.get("event", ""), reported_gain=event.get("feedback_gain", ""),
                           lower_rank=("tie" if fixed == adaptive else
                                       "fixed" if fixed < adaptive else "adaptive")))
    return result


def branch_results(gains):
    """Pair the measured decay branch with the exact archived adaptive draws."""
    path = DATA / "decay"
    log = read(path / "branch_log.csv")
    original = [r for r in read(DATA / "paired/controller_windows.csv") if r["branch"] == "A3"]
    if log[:-1] != original or (log[-1]["branch"], log[-1]["epoch"], log[-1]["event"]) != (
            "D3", "286", "decay_only"):
        raise ValueError("Branch logs disagree with the adaptive continuation or decay intervention")
    meta = json.loads((path / "paired.json").read_text())
    if (meta["seed"], meta["latent_seed"], meta["layer_noise_seed"], meta["draws"],
            meta["shared_generator_steps"], meta["final_steps_per_arm"]) != (6103,8103,9103,16,60,4):
        raise ValueError("Incorrect draw pairing or training budget")
    sequence = [r for r in gains if r["seed"] == 6103]
    if meta["shared_windows"] != list(EPOCHS)[:-1] or not all(r["same_weight"] for r in sequence[:-1]):
        raise ValueError("The shared schedule must end after window 285")
    np.testing.assert_allclose(meta["shared_weights"], [r["applied_A"] for r in sequence[:-1]], rtol=1e-12)
    np.testing.assert_allclose([meta["final_weight_A"], meta["final_weight_D"], float(log[-1]["feedback_gain"])],
                               [sequence[-1][k] for k in ("applied_A", "scheduled_D", "next_D")], rtol=1e-12)
    with np.load(DATA / "paired/draws_A.npz", allow_pickle=False) as source:
        a = source["fields"][-16:]
    with np.load(path / "draws_D3.npz", allow_pickle=False) as source:
        d = source["fields"]
    for arm, fields in (("A3", a), ("D3", d)):
        if (fields.dtype != np.uint8 or fields.shape != (16,4,100,100)
                or hashlib.sha256(fields.tobytes()).hexdigest() != meta["fields_sha256"][arm]):
            raise ValueError(f"Inconsistent branch draw {arm}")
    histories = read(path / "branch_time.csv")
    if [r["run_id"] for r in histories] != [f"D3_{i:03d}" for i in range(1,17) for _ in range(6)]:
        raise ValueError("Missing or misordered decay records")
    cols = ("time_ms", "Tmax_C", "Tmin_C", "deltaT_K", "Jmean_A_cm2", "Jmax_A_cm2")
    v = np.array([[float(r[k]) for k in cols] for r in histories]).reshape(16,6,6)
    if (not np.isfinite(v).all() or not np.all(v[:,:,0] == np.arange(6)*10)
            or np.any(v[:,:,5] < v[:,:,4]-1e-7)):
        raise ValueError("Invalid decay-branch history")
    np.testing.assert_allclose(v[:,:,1]-v[:,:,2], v[:,:,3], atol=1e-8)
    response = np.column_stack((v[:,2,5], np.trapezoid(v[:,:,3], dx=.01, axis=1)))
    loss = verified_loss(response)
    base = [r for r in read(DATA / "paired/paired_endpoints.csv") if r["run_id"].startswith("A3_")]
    rows = []
    for i, (old, ref, stack, values, score) in enumerate(zip(base,a,d,response,loss,strict=True), 1):
        if old["run_id"] != f"A3_{i:03d}" or old["stack_sha256"] != hashlib.sha256(ref.tobytes()).hexdigest():
            raise ValueError("Unexpected adaptive stack identity")
        rows.append(dict(A_id=old["run_id"], D_id=f"D3_{i:03d}", A_sha256=old["stack_sha256"],
                         D_sha256=hashlib.sha256(stack.tobytes()).hexdigest(),
                         A_J=float(old["J_FE_A_cm2"]), D_J=values[0],
                         A_I=float(old["T_FE_K_s"]), D_I=values[1],
                         A_loss=float(old["loss"]), D_loss=score, A_minus_D=float(old["loss"])-score))
    if len({r[k] for k in ("A_sha256","D_sha256") for r in rows}) != 32:
        raise ValueError("Duplicate branch input")
    return rows


def tables():
    gains = schedules()
    return {"applied_gains.csv": gains, "paired_outcomes.csv": outcomes(),
            "historical_queries.csv": historical(), "branch_pairs.csv": branch_results(gains)}


def write(path, results):
    path.mkdir(parents=True, exist_ok=False)
    for name, rows in results.items():
        with (path / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def check(path, results):
    for name, rows in results.items():
        for actual, expected in zip(rows, read(path / name), strict=True):
            if expected.keys() != actual.keys():
                raise ValueError(f"Column mismatch for {name}")
            for k, value in actual.items():
                if isinstance(value, str):
                    valid = expected[k] == value
                else:
                    valid = math.isclose(float(expected[k]), value, rel_tol=1e-10, abs_tol=1e-12)
                if not valid:
                    raise ValueError(f"Mismatch in {name}, {k}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write duplicate tables in a new directory")
    args = parser.parse_args()
    results = tables()
    check(DATA / "decay", results)
    if args.out:
        if args.out.resolve().is_relative_to(DATA.resolve()):
            parser.error("Choose an output outside data/")
        write(args.out, results)
    applied = results["applied_gains.csv"]
    same = sum(row["same_weight"] for row in applied)
    print(f"PASS: {same}/{len(applied)} adaptive windows match the decay schedule.")
    pairs = results["branch_pairs.csv"]
    shift = np.mean([r["A_minus_D"] for r in pairs])
    print(f"192 archived FE results and 16 decay draws checked. Seed 6103 mean A minus D: {shift:.6f}")
    for key in ("J", "I", "loss"):
        a, d = (np.array([r[f"{arm}_{key}"] for r in pairs]) for arm in "AD")
        print(f"{key}: A mean {a.mean():.6f} vs D {d.mean():.6f}, "
              f"{(1-a.mean()/d.mean())*100:.2f}% lower, {sum(a<d)}/16 lower, "
              f"q90 {np.quantile(a,.9):.6f} vs {np.quantile(d,.9):.6f}")


if __name__ == "__main__":
    main()
