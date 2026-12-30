"""Recompute electrical work, thermal dispersion and peak-current context from exports."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/response_context"


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def work(t_ms, power_W, end_ms):
    """Trapezoid on recorded output times only, including the requested endpoint."""
    end = np.flatnonzero(t_ms == end_ms)
    if len(end) != 1 or t_ms[0] != 0 or np.any(np.diff(t_ms) <= 0):
        raise ValueError("Check integration times")
    use = slice(None, int(end[0]) + 1)
    return float(np.trapezoid(power_W[use], t_ms[use] * 1e-3) * 1e6)


def dispersion(field):
    x = np.asarray(field, dtype=float)
    if not np.isfinite(x).all() or x.mean() <= 0:
        raise ValueError("Expected finite fields with a positive mean")
    return float(x.std(ddof=0) / x.mean())


def fine(data, cfg):
    lines = read(data / "validation/fine_power.csv")
    if len(lines) != 202:
        raise ValueError("Expected REF and ET histories at 101 time points each")
    vol = float(np.prod(np.array(cfg["domain_um"]) * 1e-6))
    face_cm2 = float(np.prod(np.array(cfg["domain_um"][1:]) * 1e-4))
    ambient = cfg["initial_temperature_K"] - 273.15
    results, profiles = {}, {}
    with np.load(data / "validation/fine_sections_20ms.npz", allow_pickle=False) as fields:
        for case in ("REF", "ET"):
            names = ("time_ms", "terminal_V", "imposed_A", "mean_joule_W_m3", "max_T_C", "max_J_A_cm2")
            t, u, i, q, temp, peak = np.array([
                [float(r[k]) for k in names] for r in lines if r["case"] == case
            ]).T
            np.testing.assert_allclose(t, np.arange(101) * 0.5, atol=1e-10, rtol=0)
            t = np.round(t, 1)
            if not np.isfinite([u, i, q, temp, peak]).all():
                raise ValueError("Nonfinite volume or terminal value")
            pulse = cfg["pulse"]
            density = pulse["j0_A_cm2"] * (
                np.exp(-pulse["a_s_inverse"] * t / 1000) - np.exp(-pulse["b_s_inverse"] * t / 1000)
            )
            np.testing.assert_allclose(i, face_cm2 * density, atol=1e-13, rtol=1e-9)
            profiles[case] = {int(ms): (float(j), float(c)) for ms, j, c in zip(t, peak, temp)
                              if ms % 10 == 0}
            item = results[case] = {}
            for ms in (20, 50):
                e = work(t, u * i, ms)
                h = work(t, q * vol, ms)
                if min(e, h) <= 0 or abs(h / e - 1) > 0.001:
                    raise ValueError("Electrical work and Joule heat disagree")
                item[f"work_{ms}ms_uJ"] = e
                item[f"joule_{ms}ms_uJ"] = h
                item[f"balance_error_{ms}ms_fraction"] = abs(h / e - 1)
            j = fields[case + "_J_A_cm2"]
            rise = fields[case + "_T_C"] - ambient
            if j.shape != (4, 41, 41) or rise.shape != j.shape or np.min(j) < 0:
                raise ValueError("Expected four section fields per channel")
            item.update(
                mean_rise_K=float(rise.mean()), temperature_sd_K=float(rise.std()),
                rise_cv=dispersion(rise), current_cv=dispersion(j),
                sd_per_work_K_per_uJ=float(rise.std() / item["work_20ms_uJ"]),
                mean_rise_per_work_K_per_uJ=float(rise.mean() / item["work_20ms_uJ"]),
                section_max_J_A_cm2=float(j.max()), volume_max_J_A_cm2=profiles[case][20][0],
                rise_cv_by_plane=[dispersion(v) for v in rise],
                current_cv_by_plane=[dispersion(v) for v in j],
            )
    keys = ("work_20ms_uJ", "work_50ms_uJ", "mean_rise_K", "temperature_sd_K", "rise_cv",
            "current_cv", "sd_per_work_K_per_uJ", "mean_rise_per_work_K_per_uJ")
    ratios = {k: results["ET"][k] / results["REF"][k] for k in keys}
    np.testing.assert_allclose(ratios["work_20ms_uJ"] * ratios["mean_rise_per_work_K_per_uJ"]
                               * ratios["rise_cv"], ratios["temperature_sd_K"], rtol=1e-12)
    return dict(cases=results, ET_over_REF=ratios), profiles["ET"]


def screening(data, et):
    records = read(data / "responses/thermal_history.csv")
    sources = read(data / "responses/structure_response.csv")
    observed = [r for r in records if r["role"] == "candidate" and float(r["time_ms"]) == 20]
    at20 = {r["record_id"]: r for r in observed}
    if (len(sources) != 300 or len(observed) != 300 or len(at20) != 300
            or {r["run_id"] for r in sources} != set(at20)):
        raise ValueError("Candidate ID mismatch")
    peaks = sorted(sources, key=lambda x: (float(x["Jmax_20ms_A_cm2"]), x["run_id"]))
    ordered = []
    for rank, row in enumerate(peaks, 1):
        key = row["run_id"]
        j = float(at20[key]["Jmax_A_cm2"])
        if not np.isfinite(j) or j <= 0 or (ordered and j <= ordered[-1]["Jmax_20ms_A_cm2"]):
            raise ValueError("Check sign, distinct current values and ascending ranks")
        np.testing.assert_allclose(j, float(row["Jmax_20ms_A_cm2"]), rtol=1e-10)
        ordered.append(dict(record_id=key, sampling_method=row["sampling_method"],
                            Jmax_20ms_A_cm2=j, ascending_rank=rank, empirical_cdf=rank / len(peaks),
                            above_800=int(j > 800)))
    repeated = read(data / "validation/holdout_history.csv")
    screen = [r for r in records if r["record_id"] == "ET_selected"]
    np.testing.assert_array_equal([float(r["time_ms"]) for r in screen], np.arange(6) * 10)
    for key in ("ET_selected", ordered[-1]["record_id"]):
        def points(rows):
            return [[float(r[k]) for k in ("time_ms", "Jmax_A_cm2", "Tmax_C")]
                    for r in rows if r["record_id"] == key]
        if len(points(records)) != 6:
            raise ValueError("Incomplete repeat history")
        np.testing.assert_allclose(points(records), points(repeated), rtol=1e-9, atol=1e-9)
    comparison = []
    for r in screen[1:]:
        ms = int(float(r["time_ms"]))
        j = float(r["Jmax_A_cm2"])
        fine_j, fine_t = et[ms]
        comparison.append(dict(time_ms=ms, screen_max_J_A_cm2=j, fine_max_J_A_cm2=fine_j,
                               J_change_percent=100 * (fine_j / j - 1),
                               screen_max_T_C=float(r["Tmax_C"]), fine_max_T_C=fine_t))
    return ordered, comparison


def build(root=ROOT):
    cfg = json.loads((root / "configs/response_parameters.json").read_text(encoding="utf-8"))
    data = root / "data"
    summary, et = fine(data, cfg)
    ordered, cross = screening(data, et)
    return summary, {"candidate_currents.csv": ordered, "et_settings.csv": cross}


def check(got, expected):
    if isinstance(got, dict):
        if set(got) != set(expected):
            raise ValueError("Reference keys changed")
        for key in got:
            check(got[key], expected[key])
    elif isinstance(got, str):
        if got != expected:
            raise ValueError("Reference label changed")
    else:
        np.testing.assert_allclose(got, np.asarray(expected, float), rtol=1e-10, atol=1e-12)


def run(out=None):
    summary, tables = build()
    if out is None:
        check(summary, json.loads((ARCHIVE / "field_summary.json").read_text(encoding="utf-8")))
        for name, rows in tables.items():
            for new, stored in zip(rows, read(ARCHIVE / name), strict=True):
                check(new, stored)
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "field_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                                 encoding="utf-8")
        for name, rows in tables.items():
            with (out / name).open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    print("Checked input work, spatial dispersion, ET response histories and 300 current peaks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write tables to a new directory. Default checks the archive.")
    run(parser.parse_args().out)
