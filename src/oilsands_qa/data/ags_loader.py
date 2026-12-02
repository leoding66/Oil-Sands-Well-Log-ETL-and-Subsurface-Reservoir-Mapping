"""Loaders for Alberta Geological Survey (SPE 006) & Open Alberta tabular picks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

AGS_DATA_SOURCES = {
    "ags_spe_006": {
        "title": "AGS Special Report 6 (SPE 006): Athabasca Oil Sands Data McMurray/Wabiskaw Deposit",
        "portal_url": "https://ags.aer.ca/publication/spe-006",
        "description": "2,193 wells (~750 with core analyses) across the McMurray Formation & Wabiskaw Member.",
    },
    "open_alberta_picks": {
        "title": "Alberta Open Government Portal: Stratigraphic & Lithological Picks (Athabasca Oil Sands)",
        "portal_url": "https://open.alberta.ca/opendata/45114050-0aff-444a-932d-1a9478a1d503",
        "description": "Public tabular stratigraphic and lithological picks across the Athabasca Oil Sands region.",
    },
}

# Flexible column aliases to accommodate raw AGS SPE 006 / Open Alberta exports
_UWI_COLS = ("uwi", "well_id", "unique_well_id", "uwi_id", "well_uwi")
_FORM_COLS = ("formation_name", "formation", "unit", "strat_unit", "pick_name")
_TOP_COLS = ("top_depth_m", "top_md", "top", "pick_depth", "depth_top_m", "md_top")
_BASE_COLS = ("base_depth_m", "base_md", "base", "depth_base_m", "md_base")
_DEPTH_COLS = ("depth_m", "dept", "md", "depth", "sample_depth")
_LITH_COLS = ("lithology", "lith", "facies", "rock_type", "core_lithology")


def _find_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _read_tabular(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if suffix in (".tsv", ".txt"):
        # Auto-detect tab vs comma
        return pd.read_csv(path, sep=None, engine="python")
    return pd.read_csv(path)


def load_stratigraphic_picks(path: Path, source_label: str = "AGS_SPE006") -> pd.DataFrame:
    """Load and normalize AGS SPE 006 or Open Alberta stratigraphic picks into standard schema."""
    if not path.exists():
        return pd.DataFrame(columns=["uwi", "formation_name", "top_depth_m", "base_depth_m", "source"])

    raw = _read_tabular(path)
    uwi_col = _find_column(list(raw.columns), _UWI_COLS)
    form_col = _find_column(list(raw.columns), _FORM_COLS)
    top_col = _find_column(list(raw.columns), _TOP_COLS)
    base_col = _find_column(list(raw.columns), _BASE_COLS)

    if not (uwi_col and form_col and top_col):
        raise ValueError(
            f"Stratigraphic picks file {path} is missing required columns "
            f"(found: {list(raw.columns)}; need UWI, formation, and top depth)."
        )

    out = pd.DataFrame(
        {
            "uwi": raw[uwi_col].astype(str).str.strip(),
            "formation_name": raw[form_col].astype(str).str.strip(),
            "top_depth_m": pd.to_numeric(raw[top_col], errors="coerce"),
            "base_depth_m": pd.to_numeric(raw[base_col], errors="coerce") if base_col else pd.NA,
            "source": raw["source"].astype(str) if "source" in raw.columns else source_label,
        }
    )
    out = out.dropna(subset=["uwi", "formation_name", "top_depth_m"]).drop_duplicates(
        subset=["uwi", "formation_name"]
    )
    return out.reset_index(drop=True)


def load_core_lithology(path: Path) -> pd.DataFrame:
    """Load core-calibrated depth-by-depth lithology labels (e.g., AGS SPE 006 core data)."""
    if not path.exists():
        return pd.DataFrame(columns=["uwi", "depth_m", "lithology"])

    raw = _read_tabular(path)
    uwi_col = _find_column(list(raw.columns), _UWI_COLS)
    depth_col = _find_column(list(raw.columns), _DEPTH_COLS)
    lith_col = _find_column(list(raw.columns), _LITH_COLS)

    if not (uwi_col and depth_col and lith_col):
        raise ValueError(
            f"Core lithology file {path} is missing required columns "
            f"(found: {list(raw.columns)}; need UWI, depth, and lithology)."
        )

    out = pd.DataFrame(
        {
            "uwi": raw[uwi_col].astype(str).str.strip(),
            "depth_m": pd.to_numeric(raw[depth_col], errors="coerce"),
            "lithology": raw[lith_col].astype(str).str.strip(),
        }
    )
    out = out.dropna(subset=["uwi", "depth_m", "lithology"]).drop_duplicates(
        subset=["uwi", "depth_m"]
    )
    return out.reset_index(drop=True)
