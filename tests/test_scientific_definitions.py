from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from image_store import image_bytes
from dmegan_examples.analysis import response_endpoints, classify_responses, check_structure_response_table, mechanical_subset, MECHANICAL_FIELDS
from dmegan_examples.morphology import microstructure_stats_single


def test_empty_field_has_finite_descriptors():
    result = microstructure_stats_single(np.zeros((64, 64)))
    assert np.isfinite(list(result.values())).all()
    assert result["area_fraction"] == 0
    assert result["component_count"] == 0


def test_components_use_four_neighbour_connectivity():
    image = np.zeros((16, 16))
    image[3, 3] = 1
    image[4, 4] = 1
    result = microstructure_stats_single(image)
    assert result["component_count"] == 2
    assert result["component_area_max"] == 1


def test_response_integrals_convert_milliseconds_to_seconds():
    endpoints = response_endpoints(ROOT / "data")
    et = next(r for r in endpoints if r["role"] == "electrothermal_reference")
    assert np.isclose(et["temperature_range_integral_K_s"], 0.4550119133198106, rtol=1e-12)
    assert np.isclose(et["maximum_temperature_rise_integral_K_s"], 4.854794161295499, rtol=1e-12)


def test_benchmark_ratios_are_dimensionless_and_self_normalized():
    records = classify_responses(response_endpoints(ROOT / "data"))
    assert len(records) == 302
    assert sum(r["role"] == "candidate" for r in records) == 300
    et = next(r for r in records if r["role"] == "electrothermal_reference")
    cm = next(r for r in records if r["role"] == "modulus_reference")
    assert et["electrothermal_ratio"] == 1
    assert cm["modulus_ratio"] == 1


def test_saved_image_collection_has_documented_sizes_and_hashes():
    import csv
    import hashlib
    from collections import Counter
    with (ROOT / "data/image_index.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    assert Counter(r["group"] for r in records) == {"characterization": 32, "ar": 20, "vae": 20, "diffusion": 20, "gan": 20, "dmegan": 500}
    for record in records:
        assert hashlib.sha256(image_bytes(ROOT, record)).hexdigest() == record["sha256"]


def test_structure_response_table_uses_matching_record_targets():
    result = check_structure_response_table(ROOT / "data", response_endpoints(ROOT / "data"))
    assert result["records"] == 300
    assert result["structural_features"] == 21
    assert result["maximum_response_difference"] < 1e-10


def test_retained_diagnostics_and_classifications():
    import csv

    rows = classify_responses(response_endpoints(ROOT / "data"))
    assert len(rows) == 302
    with (ROOT / "data/responses/structure_response.csv").open(encoding="utf-8-sig", newline="") as stream:
        source = {row["run_id"]: row for row in csv.DictReader(stream)}
    for row in rows:
        if row["role"] != "candidate":
            continue
        linked = source[row["record_id"]]
        for k, label in (("Jmax_20ms_A_cm2", "Jmax_20ms_A_cm2"),
                         ("Jmean_20ms_A_cm2", "Javg_20ms_A_cm2"),
                         ("temperature_range_integral_K_s", "cum_deltaT_Ks"),
                         ("maximum_temperature_rise_integral_K_s", "cum_Tmax_exposure_Ks")):
            assert np.isclose(row[k], float(linked[label]), rtol=1e-10, atol=1e-12)
    history = classify_responses(response_endpoints(ROOT / "data"), historical=True)
    candidates = [r for r in history if r["role"] == "candidate"]
    assert sum(r["meets_modulus_condition"] for r in candidates) == 63
    assert sum(r["meets_both_conditions"] for r in candidates) == 0
    assert sum(r["displacement_to_length_ratio"] > 0.1 for r in candidates) == 37
    assert [r["record_id"] for r in candidates if r["displacement_review"] == "at_or_above_length"] == ["SYS_100"]
    assert [r["record_id"] for r in candidates if r["current_review"] == "upper_log_outlier"] == ["SYS_094"]


def test_individual_thresholds_and_uncertain_mechanics():
    sys.path.insert(0, str(ROOT / "scripts"))
    from audit_screening import calculate

    summary, entries = calculate(ROOT)
    assert len({r["record_id"] for r in entries}) == 300
    assert list(summary["individual_pass_counts"].values()) == [39, 73, 0, 96]
    assert summary["all_four"]["modulus_only"] == 63
    assert summary["all_four"]["neither"] == 237
    assert summary["modulus_condition_unresolved"]["joint_count_upper_bound"] == 0
    assert summary["joint_upper_bound_if_flagged_currents_and_all_moduli_are_unknown"] == 0
    alternative = summary["leave_one_criterion_out_sensitivity"]["temperature_range_integral_K_s"]
    assert (alternative["electrothermal"], alternative["both"]) == (18, 5)


def test_epoch270_export_and_inference_version():
    import csv
    import json

    with (ROOT / "data/image_index.csv").open(encoding="utf-8-sig", newline="") as fp:
        retained = [r for r in csv.DictReader(fp) if r["group"] == "dmegan"]
    assert len(retained) == 500
    assert {r["source_population"] for r in retained} == {"epoch270_final_export"}
    checkpoint = json.loads((ROOT / "data/metadata.json").read_text("utf-8"))["checkpoint"]
    inference = json.loads((ROOT / "configs/inference.json").read_text("utf-8"))
    assert checkpoint["selected_epoch"] == inference["selected_epoch"] == 270

def test_pending_mechanics_are_missing_and_thermal_values_are_preserved():
    endpoints = response_endpoints(ROOT / "data")
    checked = classify_responses(endpoints)
    historical = classify_responses(endpoints, historical=True)
    pending = set()
    for row, original in zip(checked, historical, strict=True):
        for key in original.keys() - set(MECHANICAL_FIELDS) - {"scope", "mechanical_status"}:
            assert row[key] == original[key]
        if original["displacement_to_length_ratio"] > 0.1:
            assert row["role"] == "candidate"
            assert row["mechanical_status"] == "legacy_large_displacement"
            assert all(row[k] is None for k in MECHANICAL_FIELDS)
            pending.add(row["record_id"])
        else:
            assert all(row[k] == original[k] for k in MECHANICAL_FIELDS)
    assert len(pending) == 37
    subset = mechanical_subset(ROOT / "data", checked)
    assert len(subset) == 263
    ids = {r["record_id"] for r in subset}
    assert ids == {r["record_id"] for r in historical if r["role"] == "candidate"} - pending
    assert all(abs(r["displacement_um"]) <= 6 for r in subset)
    assert sum(r["meets_modulus_condition"] for r in subset) == 63
    assert sum(r["meets_both_conditions"] for r in subset) == 0


def test_displacement_cutoff_includes_equality_and_does_not_mutate_inputs():
    rows = response_endpoints(ROOT / "data")
    candidate = next(i for i, row in enumerate(rows) if row["role"] == "candidate")
    for ratio, pending in [(0.1, False), (0.100001, True), (1.0, True)]:
        rows[candidate]["displacement_to_length_ratio"] = ratio
        actual = classify_responses(rows)[candidate]
        assert (actual["modulus_ratio"] is None) == pending
        assert rows[candidate]["displacement_to_length_ratio"] == ratio


def test_post_hoc_counts_use_the_subset_denominator():
    sys.path.insert(0, str(ROOT / "scripts"))
    from audit_screening import calculate

    summary, detail = calculate(ROOT)
    post = summary["post_hoc"]
    assert post["mechanics_pending"] == 37
    assert sum(r["post_hoc_mechanics_included"] for r in detail) == 263
    assert post["mechanical_subset"]["neither"] == 200
    assert post["mechanical_subset"]["records"] == 263
    assert sum(x["records"] for x in post["by_sampling_method"].values()) == 263
    assert summary["all_four"]["records"] == post["electrothermal_records"] == 300
