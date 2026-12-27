"""Validate the archived replay, section fields, energy balance and paired face exports."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dmegan_examples.analysis import read_csv, response_endpoints, classify_responses
from check_face_displacements import evaluate


def replay(path):
    rows = read_csv(path / "replay_budgets.csv")
    b = np.array([int(row["evaluations"]) for row in rows])
    np.testing.assert_array_equal(b, np.arange(20, 101, 5))
    result = {}
    events = read_csv(path / "replay_events.csv")
    np.testing.assert_array_equal([int(row["evaluations"]) for row in events], b[1:])
    epochs = np.array([int(r["replay_epoch"]) for r in events])
    if np.any(np.diff(epochs) < 0):
        raise ValueError("Out-of-order replay epochs")
    result["recorded_events"] = len(events)
    result["repeated_epochs"] = epochs[1:][np.diff(epochs) == 0].tolist()
    for method in ("adaptive", "fixed"):
        rank = np.array([float(row[method + "_best"]) for row in rows])
        if not np.isfinite(rank).all() or np.any(np.diff(rank) > 0):
            raise ValueError("Invalid best-so-far trajectory")
        result[method] = dict(final_rank=float(rank[-1]),
                              first_final_rank_budget=int(b[np.flatnonzero(rank == rank[-1])[0]]))
    return result


def fine_fields(path):
    results = {}
    inputs = read_csv(path / "fine_power.csv")
    if len(inputs) != 202:
        raise ValueError("Expected two fine-mesh time histories")
    with (np.load(path / "fine_sections_20ms.npz", allow_pickle=False) as data,
          np.load(path / "surface_temperatures.npz", allow_pickle=False) as surface):
        for case in ("REF", "ET"):
            j = data[case + "_J_A_cm2"]
            temp = data[case + "_T_C"]
            if j.shape != (4, 41, 41) or temp.shape != j.shape or j.min() < 0:
                raise ValueError("Invalid field dimensions or current magnitude")
            if not np.isfinite(j).all() or not np.isfinite(temp).all():
                raise ValueError("Nonfinite section data")
            frames = surface[case + "_surface_T_C"]
            if frames.shape != (4, 41, 41) or not np.isfinite(frames).all():
                raise ValueError("Unexpected surface-temperature frames")
            np.testing.assert_allclose(frames[1], temp[0], rtol=0, atol=1e-9)
            k = int(np.ceil(j.size / 100))
            t, voltage, current, q, peak_t, peak_j = np.array([
                [float(r[key]) for key in ("time_ms", "terminal_V", "imposed_A", "mean_joule_W_m3",
                                           "max_T_C", "max_J_A_cm2")]
                for r in inputs if r["case"] == case]).T
            np.testing.assert_allclose(t, np.arange(101) * 0.5, atol=1e-10)
            t = t * 0.001
            np.testing.assert_allclose(current, 1.2e-4 * (np.exp(-20*t)-np.exp(-100*t)), atol=1e-13)
            energy = float(np.trapezoid(voltage * current, t))
            heat = float(np.trapezoid(q, t) * (60e-6 * 60e-6 * 20e-6))
            if min(energy, heat) <= 0 or abs(heat / energy - 1) > 0.001:
                raise ValueError("Check power units and the integrated Joule term")
            results[case] = dict(
                surface_peak_C_by_ms={str(ms): float(arr.max())
                                      for ms, arr in zip((5, 20, 35, 50), frames)},
                sampled_nodes=j.size, tail_nodes=k, tail_mean_A_cm2=float(np.sort(j.ravel())[-k:].mean()),
                count_above_50=int(np.sum(j > 50)), pooled_temperature_sd_K=float(np.std(temp)),
                fraction_at_least_30=np.mean(j >= 30, axis=(1, 2)).tolist(),
                input_energy_uJ=energy*1e6, integrated_joule_heat_uJ=heat*1e6,
                relative_balance_discrepancy=abs(heat/energy-1),
                volume_peak_current_20ms_A_cm2=float(peak_j[40]), volume_peak_temperature_20ms_C=float(peak_t[40]))
    results["percent_decrease_from_REF"] = {
        k: 100*(1-results["ET"][k]/results["REF"][k])
        for k in ("tail_mean_A_cm2", "count_above_50", "pooled_temperature_sd_K", "input_energy_uJ")}
    return results


def faces(root):
    path = root / "data/validation"
    original = read_csv(root / "data/responses/mechanical_response.csv")
    roles = {r["record_id"]: r["role"] for r in original}
    fixed = read_csv(path / "fixed_faces.csv")
    legacy = read_csv(path / "original_support_faces.csv")
    for expected_id, collection in [("fixed_x0", fixed), ("rigid_motion_suppression", legacy)]:
        if len(collection) != len(roles) or {r["record_id"] for r in collection} != set(roles):
            raise ValueError("Unpaired mechanical case")
        if any(r["support_id"] != expected_id or float(r["pressure_Pa"]) != 1e6
               or float(r["length_um"]) != 60 for r in collection):
            raise ValueError("Unexpected boundary condition, pressure or length")
    pairing = {r["record_id"]: r for r in legacy}
    u = np.array([float(pairing[k]["loaded_ux_um"]) for k in roles])
    v = np.array([float(pairing[k]["opposite_ux_um"]) for k in roles])
    old = np.array([float(r["displacement_um"]) for r in original])
    if not np.isfinite([u, v]).all():
        raise ValueError("Invalid signed means")
    np.testing.assert_allclose(abs(u), old, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose([float(row["opposite_ux_um"]) for row in fixed], 0, atol=1e-10)
    rec, summary = evaluate(fixed, roles)
    moduli = {r["record_id"]: r["apparent_modulus_GPa"] for r in rec}
    et = classify_responses(response_endpoints(root / "data"), historical=True)
    passes = {r["record_id"] for r in et if r["role"] == "candidate" and r["electrothermal_ratio"] <= 1}
    summary.update(max_nominal_strain=max(r["apparent_compressive_strain"] for r in rec),
                   ET_GPa=moduli["ET_selected"], SYS_100_GPa=moduli["SYS_100"],
                   both=sum(moduli[key] >= summary["reference_GPa"] for key in passes))
    # Opposite minus loaded in the same coordinate system. Preserve the
    # sign, including cases for which no compressive modulus can be inferred.
    signed = dict(zip(roles, v - u))
    relative = {k: 1e6 * 1e-9 * 60 / float(d) for k, d in signed.items() if d > 0}
    cm = relative["CM_selected"]
    eligible = [e for k, e in relative.items() if roles[k] == "candidate"]
    return dict(original_support=dict(
        paired_CM_GPa=cm, paired_ET_GPa=relative["ET_selected"],
        paired_SYS_100_um=float(signed["SYS_100"]),
        positive_shortening_candidates=len(eligible),
        at_least_CM_among_positive=sum(e >= cm for e in eligible),
        nonpositive_and_large_magnitude=int(np.sum((v-u <= 0) & (np.abs(u) > 6))),
        max_loaded_magnitude_difference_um=float(np.max(abs(abs(u) - old))),
        nonpositive_shortening=[k for k, d in zip(roles, v-u) if d <= 0],
        signed_shortening_range_um=[float(min(v-u)), float(max(v-u))]),
        fixed_support=summary)


def audit(root):
    path = root / "data/validation"
    return dict(replay=replay(path), fine_fields=fine_fields(path), compression=faces(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    dest = parser.parse_args().out.resolve()
    if dest.exists() or dest.is_relative_to(ROOT / "data"):
        parser.error("Choose a new output directory outside data/")
    report = audit(ROOT)
    dest.mkdir(parents=True)
    text = json.dumps(report, allow_nan=False, indent=2)
    (dest / "evidence.json").write_text(text + "\n", encoding="utf-8")
    print(text)
