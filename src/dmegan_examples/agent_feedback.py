"""Event-triggered, differentiable COMSOL-surrogate feedback for DME-GAN.

The module is intentionally independent from the GAN implementation.  It learns
an ensemble surrogate from real lightweight COMSOL endpoints, exposes a
differentiable upper-confidence-bound risk to the generator, and changes the
feedback gain only when an event controller detects stagnation, excessive
epistemic uncertainty, or coupled physics/realism deterioration.

COMSOL itself remains a non-differentiable high-fidelity oracle.  Gradients flow
through the frozen ensemble surrogate, never through COMSOL.
"""
import csv
from decimal import Decimal, ROUND_CEILING
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


FEATURE_COLUMNS = (
    "mean_gray_0_1_mean", "mean_gray_0_1_section_sd", "mean_gray_0_1_section_range",
    "std_gray_0_1_mean", "std_gray_0_1_section_sd", "std_gray_0_1_section_range",
    "rho_carbon_fraction_mean", "rho_carbon_fraction_section_sd", "rho_carbon_fraction_section_range",
    "U_uniformity_mean", "U_uniformity_section_sd", "U_uniformity_section_range",
    "A_agglomeration_mean", "A_agglomeration_section_sd", "A_agglomeration_section_range",
    "I_interface_density_mean", "I_interface_density_section_sd", "I_interface_density_section_range",
    "R_autocorrelation_length_mean", "R_autocorrelation_length_section_sd", "R_autocorrelation_length_section_range",
)
TARGET_COLUMNS = ("Jmax_20ms_A_cm2", "cum_deltaT_Ks")


def _read_numeric_csv(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows.extend(csv.DictReader(handle))
    if not rows:
        raise ValueError("Physics feedback database is empty: %s" % path)
    if any(row.get("feature_schema") != "soft21-grid100-v1" for row in rows):
        raise ValueError("Feedback requires the released soft21-grid100-v1 encoding")
    x = np.asarray([[float(row[name]) for name in FEATURE_COLUMNS] for row in rows], dtype=np.float64)
    y = np.asarray([[float(row[name]) for name in TARGET_COLUMNS] for row in rows], dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Physics feedback database contains non-finite values")
    identifiers = [row["run_id"] for row in rows]
    if len(set(identifiers)) != len(identifiers) or any(not key.strip() for key in identifiers):
        raise ValueError("Duplicate or blank run identifier")
    if (y <= 0).any():
        raise ValueError("Expected positive peak and temperature-range integral")
    if path.name == "feedback_soft21.csv":
        from .analysis import response_endpoints
        expected = {q["record_id"]: (q["Jmax_20ms_A_cm2"], q["temperature_range_integral_K_s"])
                    for q in response_endpoints(path.parents[1]) if q["role"] == "candidate"}
        if set(identifiers) != set(expected):
            raise ValueError("Candidate IDs differ between feedback and response records")
        if not np.allclose(y, [expected[i] for i in identifiers], rtol=1e-10, atol=1e-10):
            raise ValueError("Feedback targets differ from integrated response records")
    return x, y


def _robust_scale(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    centre = np.median(values, axis=0)
    q25, q75 = np.percentile(values, [25.0, 75.0], axis=0)
    scale = np.maximum(q75 - q25, 1e-6)
    return centre, scale
