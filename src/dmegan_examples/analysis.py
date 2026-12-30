"""Image preparation and screening of retained response records."""
from pathlib import Path
import csv
import math
import numpy as np
from PIL import Image

GAUGE_LENGTH_UM = 60.0
REVIEW_LIMIT = 0.10
MECHANICAL_FIELDS = (
    "compressive_modulus_GPa", "modulus_ratio", "displacement_to_length_ratio",
    "meets_modulus_condition", "meets_both_conditions",
)

ELECTROTHERMAL_KEYS = (
    "Jmean_20ms_A_cm2", "Jmax_20ms_A_cm2",
    "temperature_range_integral_K_s", "maximum_temperature_rise_integral_K_s",
)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_carbon_field(path, image_size=512):
    """Apply the retained reference-image preprocessing in numeric precision."""
    with Image.open(path) as source:
        red = np.asarray(source.convert("RGB"), dtype=np.float32)[..., 0]
    image = Image.fromarray(np.clip(red, 0, 255).astype(np.uint8))
    if image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def response_endpoints(data_root):
    """Integrate temperature histories and retain the stated endpoint units."""
    data_root = Path(data_root)
    histories = read_csv(data_root / "responses/thermal_history.csv")
    mechanics = read_csv(data_root / "responses/mechanical_response.csv")
    if len({r["record_id"] for r in mechanics}) != len(mechanics):
        raise ValueError("Repeated mechanical record identifiers")
    if {r["record_id"] for r in histories} != {r["record_id"] for r in mechanics}:
        raise ValueError("Thermal and mechanical record identifiers differ")
    counts = {role: sum(r["role"] == role for r in mechanics)
              for role in ("candidate", "electrothermal_reference", "modulus_reference")}
    if counts != {"candidate": 300, "electrothermal_reference": 1, "modulus_reference": 1} or len(mechanics) != 302:
        raise ValueError("Expected 300 candidates and one reference of each type")
    output = []
    for mechanical in mechanics:
        record_id = mechanical["record_id"]
        thermal = sorted((r for r in histories if r["record_id"] == record_id), key=lambda r: float(r["time_ms"]))
        time_ms = np.array([float(r["time_ms"]) for r in thermal])
        if not np.array_equal(time_ms, [0, 10, 20, 30, 40, 50]):
            raise ValueError(f"Unexpected time coordinates for {record_id}")
        if any(r["role"] != mechanical["role"] for r in thermal):
            raise ValueError(f"Inconsistent record roles for {record_id}")
        tmax = np.array([float(r["Tmax_C"]) for r in thermal])
        tmin = np.array([float(r["Tmin_C"]) for r in thermal])
        delta = np.array([float(r["DeltaT_K"]) for r in thermal])
        jmean = np.array([float(r["Jmean_A_cm2"]) for r in thermal])
        jmax = np.array([float(r["Jmax_A_cm2"]) for r in thermal])
        if not np.isfinite(np.stack([tmax, tmin, delta, jmean, jmax])).all():
            raise ValueError(f"Non-finite response in {record_id}")
        if not np.allclose(delta, tmax - tmin, atol=1e-9, rtol=1e-9):
            raise ValueError(f"Temperature difference does not match extrema in {record_id}")
        if jmax[2] <= 0 or (jmean < 0).any() or (jmax < jmean).any() or (delta < -1e-9).any():
            raise ValueError(f"Invalid response ordering in {record_id}")
        displacement = float(mechanical["displacement_um"])
        modulus = float(mechanical["compressive_modulus_GPa"])
        if not math.isfinite(displacement) or displacement == 0 or not math.isfinite(modulus) or modulus <= 0:
            raise ValueError(f"Invalid mechanical response in {record_id}")
        if not math.isclose(0.001 * GAUGE_LENGTH_UM / abs(displacement), modulus, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"Inconsistent compression units in {record_id}")
        # Store the ratio as a diagnostic. The export has no second face
        # displacement from which to verify the relative axial movement.
        output.append(dict(
            record_id=record_id, role=mechanical["role"],
            Jmean_20ms_A_cm2=float(jmean[2]), Jmax_20ms_A_cm2=float(jmax[2]),
            temperature_range_integral_K_s=float(np.trapezoid(delta, time_ms * 1e-3)),
            maximum_temperature_rise_integral_K_s=float(np.trapezoid(tmax - 20, time_ms * 1e-3)),
            compressive_modulus_GPa=modulus,
            displacement_to_length_ratio=abs(displacement) / GAUGE_LENGTH_UM,
        ))
    return output


def classify_responses(endpoints, *, historical=False):
    """Keep all electrical and thermal endpoints. Withhold flagged mechanics by default.

    historical=True reproduces the original benchmark arithmetic for audit only.
    A missing decision must not be counted as a failed mechanical criterion.
    """
    et = [r for r in endpoints if r["role"] == "electrothermal_reference"]
    cm = [r for r in endpoints if r["role"] == "modulus_reference"]
    if len(et) != 1 or len(cm) != 1:
        raise ValueError("Exactly one reference of each type is required")
    et, cm = et[0], cm[0]
    if any(et[k] <= 0 for k in ELECTROTHERMAL_KEYS) or cm["compressive_modulus_GPa"] <= 0:
        raise ValueError("Benchmark denominators must be positive")
    if not historical and cm["displacement_to_length_ratio"] > REVIEW_LIMIT:
        raise ValueError("The mechanical reference exceeds the displacement review limit")
    peaks = [r["Jmax_20ms_A_cm2"] for r in endpoints if r["role"] == "candidate"]
    if not peaks or min(peaks) <= 0:
        raise ValueError("The current diagnostic requires positive candidate peaks")
    q1, q3 = np.percentile(np.log(peaks), [25, 75])
    log_fence = q3 + 3 * (q3 - q1)
    output = []
    for row in endpoints:
        item = row.copy()
        item["electrothermal_ratio"] = max(row[k] / et[k] for k in ELECTROTHERMAL_KEYS)
        item["modulus_ratio"] = row["compressive_modulus_GPa"] / cm["compressive_modulus_GPa"]
        item["meets_electrothermal_condition"] = item["electrothermal_ratio"] <= 1
        item["meets_modulus_condition"] = item["modulus_ratio"] >= 1
        item["meets_both_conditions"] = item["meets_electrothermal_condition"] and item["meets_modulus_condition"]
        item["displacement_to_length_ratio"] = item.pop("displacement_to_length_ratio")
        item["scope"] = "historical_screening" if historical else "post_hoc_quality_screen"
        item["relative_displacement_status"] = "legacy_single_face_see_data_relative"
        ratio = row["displacement_to_length_ratio"]
        item["displacement_review"] = ("at_or_above_length" if ratio >= 1.0
                                       else "above_10_percent" if ratio > REVIEW_LIMIT else "within_review_limit")
        item["current_review"] = ("upper_log_outlier" if math.log(row["Jmax_20ms_A_cm2"]) > log_fence
                                  else "within_upper_fence")
        if historical:
            item["mechanical_status"] = "archived_unverified"
        elif ratio > REVIEW_LIMIT:
            item["mechanical_status"] = "legacy_large_displacement"
            for name in MECHANICAL_FIELDS:
                item[name] = None
        else:
            item["mechanical_status"] = "within_limit_unverified"
        output.append(item)
    return output


def check_structure_response_table(data_root, endpoints):
    """Check the retained feature table against the corresponding responses."""
    rows = read_csv(Path(data_root) / "responses/structure_response.csv")
    expected = {r["record_id"]: r for r in endpoints if r["role"] == "candidate"}
    if len(rows) != len(expected) or {r["run_id"] for r in rows} != set(expected):
        raise ValueError("Structure-response records do not match candidate identifiers")
    columns = [key for key in rows[0] if key.endswith(("_mean", "_section_sd", "_section_range"))]
    if len(columns) != 21:
        raise ValueError("Expected 21 retained structural features")
    feature_values = np.array([[float(r[k]) for k in columns] for r in rows])
    if not np.isfinite(feature_values).all():
        raise ValueError("Non-finite retained structural feature")
    maximum_difference = 0.0
    pairs = [
        ("Javg_20ms_A_cm2", "Jmean_20ms_A_cm2"),
        ("Jmax_20ms_A_cm2", "Jmax_20ms_A_cm2"),
        ("cum_deltaT_Ks", "temperature_range_integral_K_s"),
        ("cum_Tmax_exposure_Ks", "maximum_temperature_rise_integral_K_s"),
        ("Keff_GPa", "compressive_modulus_GPa"),
    ]
    for row in rows:
        target = expected[row["run_id"]]
        for source_key, target_key in pairs:
            original, recalculated = float(row[source_key]), target[target_key]
            if not math.isclose(original, recalculated, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f"Response mismatch in {row['run_id']}: {source_key}")
            maximum_difference = max(maximum_difference, abs(original - recalculated))
    return dict(records=len(rows), structural_features=21, finite_features=True,
                maximum_response_difference=maximum_difference)


def mechanical_subset(data_root, screening):
    """Export candidate-only mechanics for the post-hoc example, excluding references."""
    raw = read_csv(Path(data_root) / "responses/mechanical_response.csv")
    displacement = {row["record_id"]: float(row["displacement_um"]) for row in raw}
    cohort = {row["run_id"]: row["sampling_method"] for row in read_csv(
        Path(data_root) / "responses/structure_response.csv")}
    result = []
    for row in screening:
        if row["scope"] != "post_hoc_quality_screen":
            raise ValueError("Use the default quality screen to construct the subset")
        if row["role"] != "candidate":
            continue
        key = row["record_id"]
        value = displacement[key]
        if abs(value) / GAUGE_LENGTH_UM > REVIEW_LIMIT:
            if any(row[k] is not None for k in MECHANICAL_FIELDS):
                raise ValueError(f"Expected missing mechanical values for {key}")
            continue
        if not math.isclose(row["displacement_to_length_ratio"], abs(value) / GAUGE_LENGTH_UM):
            raise ValueError(f"Mechanical record mismatch for {key}")
        result.append(dict(
            record_id=key, sampling_method=cohort[key], displacement_um=value,
            displacement_to_length_ratio=row["displacement_to_length_ratio"],
            compressive_modulus_GPa=row["compressive_modulus_GPa"],
            modulus_ratio=row["modulus_ratio"], meets_modulus_condition=row["meets_modulus_condition"],
            meets_both_conditions=row["meets_both_conditions"],
            mechanical_status=row["mechanical_status"],
        ))
    return result
