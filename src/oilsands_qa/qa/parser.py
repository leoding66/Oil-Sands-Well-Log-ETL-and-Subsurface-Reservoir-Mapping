"""Parse .LAS well log files with lasio and manage multi-well projects via welly."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import lasio
import numpy as np
import pandas as pd

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=UserWarning, message=".*pkg_resources.*")
    from welly import Project, Well

from oilsands_qa.config import CURVE_ALIASES


@dataclass
class ParsedWell:
    """Normalized representation of one parsed .LAS well."""

    header: dict[str, Any]
    curve_units: dict[str, str]
    mnemonic_map: dict[str, str]  # raw mnemonic -> standard mnemonic
    raw_df: pd.DataFrame          # indexed by depth_m with standardized column names
    las: lasio.LASFile
    welly_well: Well


def _safe_header_value(section: Any, key: str, default: Any = None) -> Any:
    try:
        item = section[key]
        val = item.value
        if val is None or (isinstance(val, str) and not val.strip()):
            return default
        return val
    except (KeyError, AttributeError):
        return default


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None:
        return default
    try:
        out = float(val)
        return default if np.isnan(out) else out
    except (TypeError, ValueError):
        return default


def _parse_log_date(val: Any) -> date | None:
    if val is None:
        return None
    text = str(val).strip()
    if not text:
        return None
    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date()


def map_to_standard_mnemonic(mnemonic: str) -> str:
    """Map raw LAS curve mnemonics (e.g. ILD, RHOZ) to canonical names (RESD, RHOB)."""
    upper = mnemonic.strip().upper()
    for standard, aliases in CURVE_ALIASES.items():
        if upper in aliases:
            return standard
    return upper


def parse_las_file(las_path: Path) -> ParsedWell:
    """Read a .LAS file using lasio and welly, returning normalized headers and curve data."""
    las = lasio.read(str(las_path))

    # Load into welly as well for multi-well project management and welly.quality checks
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        welly_well = Well.from_las(str(las_path))

    # Extract depth vector and curves DataFrame via lasio
    df = las.df().reset_index()
    depth_col = df.columns[0]
    depth_unit = ""
    try:
        depth_unit = (las.curves[0].unit or "M").strip().upper()
    except Exception:
        depth_unit = "M"

    curve_units: dict[str, str] = {}
    mnemonic_map: dict[str, str] = {}
    rename_cols: dict[str, str] = {depth_col: "DEPT"}

    for curve in las.curves[1:]:
        raw_mnem = curve.mnemonic.strip()
        std_mnem = map_to_standard_mnemonic(raw_mnem)
        curve_units[raw_mnem] = (curve.unit or "").strip().upper()
        mnemonic_map[raw_mnem] = std_mnem
        # Avoid overwriting an already-mapped primary canonical curve
        if std_mnem not in rename_cols.values():
            rename_cols[raw_mnem] = std_mnem

    std_df = df.rename(columns=rename_cols)
    # Convert depth to meters if file uses feet
    if depth_unit in ("FT", "F", "FEET"):
        std_df["DEPT"] = std_df["DEPT"] * 0.3048

    depths = pd.to_numeric(std_df["DEPT"], errors="coerce").dropna()
    start_depth = _safe_float(_safe_header_value(las.well, "STRT"), float(depths.min()))
    stop_depth = _safe_float(_safe_header_value(las.well, "STOP"), float(depths.max()))
    step_val = _safe_float(_safe_header_value(las.well, "STEP"))
    if step_val is None or step_val <= 0:
        diffs = np.diff(np.sort(depths.to_numpy()))
        step_val = float(np.median(diffs[diffs > 0])) if len(diffs) else 0.5

    uwi = str(_safe_header_value(las.well, "UWI", las_path.stem)).strip()
    well_name = str(_safe_header_value(las.well, "WELL", uwi)).strip()
    operator = str(_safe_header_value(las.well, "COMP", "UNKNOWN")).strip()
    field = str(_safe_header_value(las.well, "FLD", "ATHABASCA OIL SANDS")).strip()
    province = str(_safe_header_value(las.well, "PROV", "ALBERTA")).strip()
    country = str(_safe_header_value(las.well, "CTRY", "CANADA")).strip()
    latitude = _safe_float(_safe_header_value(las.well, "LATI"), 56.95)
    longitude = _safe_float(_safe_header_value(las.well, "LONG"), -111.50)
    kb_elev = _safe_float(
        _safe_header_value(las.params, "EKB", _safe_header_value(las.well, "KB")),
        300.0,
    )
    log_date = _parse_log_date(_safe_header_value(las.well, "DATE"))

    header = {
        "uwi": uwi,
        "well_name": well_name,
        "operator": operator,
        "field": field,
        "province": province,
        "country": country,
        "latitude": latitude,
        "longitude": longitude,
        "kb_elev_m": kb_elev,
        "start_depth_m": round(float(start_depth), 3),
        "stop_depth_m": round(float(stop_depth), 3),
        "step_m": round(float(step_val), 4),
        "depth_unit": depth_unit or "M",
        "log_date": log_date,
        "source_file": las_path.name,
    }

    std_df["UWI"] = uwi
    return ParsedWell(
        header=header,
        curve_units=curve_units,
        mnemonic_map=mnemonic_map,
        raw_df=std_df,
        las=las,
        welly_well=welly_well,
    )


def load_las_project(las_dir: Path) -> tuple[list[ParsedWell], Project]:
    """Parse all .las/.LAS files in a directory and bundle them into a welly.Project."""
    las_paths = sorted(
        p for p in las_dir.iterdir() if p.is_file() and p.suffix.lower() == ".las"
    )
    if not las_paths:
        raise FileNotFoundError(f"No .LAS files found in {las_dir}")

    parsed_wells = [parse_las_file(p) for p in las_paths]
    welly_project = Project([pw.welly_well for pw in parsed_wells])
    return parsed_wells, welly_project
