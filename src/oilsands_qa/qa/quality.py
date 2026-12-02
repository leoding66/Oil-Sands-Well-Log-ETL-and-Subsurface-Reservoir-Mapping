"""Automated wireline log QA engine powered by welly.quality."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=UserWarning, message=".*pkg_resources.*")
    import welly.quality as wq

from oilsands_qa.config import (
    CANONICAL_UNITS,
    CURVE_ALIASES,
    CURVE_VALID_RANGES,
    PipelineConfig,
)
from oilsands_qa.qa.parser import ParsedWell

KEY_LOG_CURVES = ("GR", "RESD", "RHOB", "NPHI")


@dataclass
class WellQAResult:
    """Structured QA evaluation for a single well."""

    uwi: str
    qa_status: str              # PASS, WARN, FAIL
    completeness_pct: float
    flagged_checks_cnt: int
    curve_stats: list[dict[str, Any]]
    qa_flags: list[dict[str, Any]]
    welly_qc_table: dict[str, dict[str, bool]]


def _longest_flat_run(values: np.ndarray) -> int:
    """Compute maximum consecutive run length of identical non-NaN sensor readings."""
    valid = values[~np.isnan(values)]
    if len(valid) < 2:
        return 0
    diffs = np.diff(valid)
    max_run = 1
    current = 1
    for d in diffs:
        if np.isclose(d, 0.0, atol=1e-7):
            current += 1
            if current > max_run:
                max_run = current
        else:
            current = 1
    return max_run


def build_welly_quality_tests() -> dict[str, list[Any]]:
    """Define welly.quality test rules covering gaps, NaNs, flatlines, ranges, and units."""
    return {
        "Each": [
            wq.no_flat,
            wq.no_gaps,
            wq.no_nans,
            wq.no_spikes(tolerance=8),
        ],
        "GR": [
            wq.all_between(*CURVE_VALID_RANGES["GR"]),
            wq.check_units(list(CANONICAL_UNITS["GR"])),
        ],
        "RESD": [
            wq.all_between(*CURVE_VALID_RANGES["RESD"]),
            wq.check_units(list(CANONICAL_UNITS["RESD"])),
        ],
        "RHOB": [
            wq.all_between(*CURVE_VALID_RANGES["RHOB"]),
            wq.check_units(list(CANONICAL_UNITS["RHOB"])),
        ],
        "NPHI": [
            wq.all_between(*CURVE_VALID_RANGES["NPHI"]),
            wq.check_units(list(CANONICAL_UNITS["NPHI"])),
        ],
    }


def _alias_dict_for_welly() -> dict[str, list[str]]:
    return {std: list(aliases) for std, aliases in CURVE_ALIASES.items()}


def run_well_qa(parsed_well: ParsedWell, config: PipelineConfig | None = None) -> WellQAResult:
    """Run welly.quality + petrophysical range/unit/completeness QA checks on a well."""
    cfg = config or PipelineConfig()
    uwi = parsed_well.header["uwi"]
    tests = build_welly_quality_tests()
    alias_map = _alias_dict_for_welly()

    # Execute welly.quality automated QC across all available curves
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        welly_qc = wq.qc_data_well(parsed_well.welly_well, tests=tests, alias=alias_map)

    qa_flags: list[dict[str, Any]] = []
    curve_stats: list[dict[str, Any]] = []
    completeness_values: list[float] = []

    # Check depth unit consistency
    depth_unit = parsed_well.header["depth_unit"]
    depth_unit_ok = depth_unit in ("M", "METRES", "METERS")
    qa_flags.append(
        {
            "uwi": uwi,
            "curve_mnemonic": "DEPT",
            "check_name": "depth_unit_meters",
            "severity": "WARN",
            "passed": depth_unit_ok,
            "metric_value": 1.0 if depth_unit_ok else 0.0,
            "details": f"Depth unit is '{depth_unit}' (expected 'M')",
        }
    )

    # Check presence of required petrophysical curves
    present_std = set(parsed_well.mnemonic_map.values())
    for req_curve in KEY_LOG_CURVES:
        if req_curve not in present_std:
            qa_flags.append(
                {
                    "uwi": uwi,
                    "curve_mnemonic": req_curve,
                    "check_name": "required_curve_present",
                    "severity": "FAIL",
                    "passed": False,
                    "metric_value": 0.0,
                    "details": f"Required curve '{req_curve}' is missing from LAS file",
                }
            )
            completeness_values.append(0.0)

    # Evaluate each curve in the LAS file
    for raw_mnem, std_mnem in parsed_well.mnemonic_map.items():
        if std_mnem not in parsed_well.raw_df.columns:
            continue

        series = pd.to_numeric(parsed_well.raw_df[std_mnem], errors="coerce")
        arr = series.to_numpy(dtype=float)
        n_total = len(arr)
        n_missing = int(np.isnan(arr).sum())
        missing_pct = round(100.0 * n_missing / max(n_total, 1), 2)

        if std_mnem in KEY_LOG_CURVES:
            completeness_values.append(100.0 - missing_pct)

        valid_arr = arr[~np.isnan(arr)]
        min_val = float(np.min(valid_arr)) if len(valid_arr) else None
        max_val = float(np.max(valid_arr)) if len(valid_arr) else None
        mean_val = float(np.mean(valid_arr)) if len(valid_arr) else None
        std_val = float(np.std(valid_arr)) if len(valid_arr) else None

        unit = parsed_well.curve_units.get(raw_mnem, "")
        expected_units = CANONICAL_UNITS.get(std_mnem, ())
        expected_unit_str = expected_units[0] if expected_units else ""
        unit_mismatch = bool(expected_units) and (unit not in expected_units)

        curve_stats.append(
            {
                "uwi": uwi,
                "mnemonic": raw_mnem,
                "standard_mnemonic": std_mnem,
                "unit": unit,
                "expected_unit": expected_unit_str,
                "unit_mismatch": unit_mismatch,
                "sample_count": n_total,
                "missing_count": n_missing,
                "missing_pct": missing_pct,
                "min_val": round(min_val, 4) if min_val is not None else None,
                "max_val": round(max_val, 4) if max_val is not None else None,
                "mean_val": round(mean_val, 4) if mean_val is not None else None,
                "std_val": round(std_val, 4) if std_val is not None else None,
            }
        )

        # 1. Missing values / NaN gap check (augmented with welly.quality no_gaps / no_nans)
        welly_curve_qc = welly_qc.get(raw_mnem, welly_qc.get(std_mnem, {}))
        if missing_pct >= cfg.fail_missing_pct:
            qa_flags.append(
                {
                    "uwi": uwi,
                    "curve_mnemonic": raw_mnem,
                    "check_name": "missing_data_gaps",
                    "severity": "FAIL",
                    "passed": False,
                    "metric_value": missing_pct,
                    "details": f"{missing_pct:.2f}% missing/NaN samples (threshold >= {cfg.fail_missing_pct}%)",
                }
            )
        elif missing_pct >= cfg.warn_missing_pct or not welly_curve_qc.get("no_gaps", True):
            qa_flags.append(
                {
                    "uwi": uwi,
                    "curve_mnemonic": raw_mnem,
                    "check_name": "missing_data_gaps",
                    "severity": "WARN",
                    "passed": False,
                    "metric_value": missing_pct,
                    "details": f"{missing_pct:.2f}% missing/NaN gap detected by welly.quality.no_gaps",
                }
            )
        else:
            qa_flags.append(
                {
                    "uwi": uwi,
                    "curve_mnemonic": raw_mnem,
                    "check_name": "missing_data_gaps",
                    "severity": "INFO",
                    "passed": True,
                    "metric_value": missing_pct,
                    "details": f"No significant gaps ({missing_pct:.2f}% missing)",
                }
            )

        # 2. Constant / flatline sensor check (welly.quality.no_flat + run length)
        flat_run = _longest_flat_run(arr)
        welly_no_flat = bool(welly_curve_qc.get("no_flat", True))
        flat_failed = (flat_run >= cfg.max_flat_run) or (not welly_no_flat and flat_run >= 4)
        qa_flags.append(
            {
                "uwi": uwi,
                "curve_mnemonic": raw_mnem,
                "check_name": "no_flatline_values",
                "severity": "FAIL" if flat_failed else "INFO",
                "passed": not flat_failed,
                "metric_value": float(flat_run),
                "details": (
                    f"Constant/stuck sensor flatline detected ({flat_run} consecutive identical samples)"
                    if flat_failed
                    else f"Max constant run length: {flat_run} samples"
                ),
            }
        )

        # 3. Physical sensor range / out-of-range spikes check (welly.quality.all_between)
        if std_mnem in CURVE_VALID_RANGES:
            lo, hi = CURVE_VALID_RANGES[std_mnem]
            out_of_range_cnt = int(((valid_arr < lo) | (valid_arr > hi)).sum())
            welly_range_ok = bool(welly_curve_qc.get("all_between", out_of_range_cnt == 0))
            range_passed = (out_of_range_cnt == 0) and welly_range_ok
            qa_flags.append(
                {
                    "uwi": uwi,
                    "curve_mnemonic": raw_mnem,
                    "check_name": "physical_range_spikes",
                    "severity": "FAIL" if not range_passed else "INFO",
                    "passed": range_passed,
                    "metric_value": float(out_of_range_cnt),
                    "details": (
                        f"{out_of_range_cnt} sample(s) outside [{lo}, {hi}] "
                        f"(observed min={min_val:.2f}, max={max_val:.2f})"
                        if not range_passed and min_val is not None and max_val is not None
                        else f"All samples within physical bounds [{lo}, {hi}]"
                    ),
                }
            )

        # 4. Unit consistency check (welly.quality.check_units)
        if expected_units:
            qa_flags.append(
                {
                    "uwi": uwi,
                    "curve_mnemonic": raw_mnem,
                    "check_name": "unit_consistency",
                    "severity": "WARN" if unit_mismatch else "INFO",
                    "passed": not unit_mismatch,
                    "metric_value": 0.0 if unit_mismatch else 1.0,
                    "details": (
                        f"Unit mismatch: got '{unit}', expected one of {expected_units}"
                        if unit_mismatch
                        else f"Unit '{unit}' matches CWLS standard"
                    ),
                }
            )

    failed_flags = [f for f in qa_flags if not f["passed"]]
    has_fail = any(f["severity"] == "FAIL" for f in failed_flags)
    has_warn = any(f["severity"] == "WARN" for f in failed_flags)
    if has_fail:
        qa_status = "FAIL"
    elif has_warn:
        qa_status = "WARN"
    else:
        qa_status = "PASS"

    completeness_pct = round(float(np.mean(completeness_values)), 2) if completeness_values else 0.0

    # Update header dict with QA summary
    parsed_well.header["qa_status"] = qa_status
    parsed_well.header["completeness_pct"] = completeness_pct
    parsed_well.header["flagged_checks_cnt"] = len(failed_flags)

    return WellQAResult(
        uwi=uwi,
        qa_status=qa_status,
        completeness_pct=completeness_pct,
        flagged_checks_cnt=len(failed_flags),
        curve_stats=curve_stats,
        qa_flags=qa_flags,
        welly_qc_table=welly_qc,
    )


def run_project_qa(
    parsed_wells: list[ParsedWell], config: PipelineConfig | None = None
) -> list[WellQAResult]:
    """Run automated QA checks across every well in the project."""
    return [run_well_qa(pw, config=config) for pw in parsed_wells]
