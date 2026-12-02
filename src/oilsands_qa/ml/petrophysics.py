"""Clean wireline curves, compute petrophysical logs, and calculate McMurray net pay."""

from __future__ import annotations

import numpy as np
import pandas as pd

from oilsands_qa.config import CURVE_VALID_RANGES, PipelineConfig
from oilsands_qa.qa.parser import ParsedWell

MODEL_FEATURES: tuple[str, ...] = (
    "GR",
    "LOG10_RESD",
    "RHOB",
    "NPHI",
    "VSH",
    "PHID",
    "PHIE",
    "DN_SEP",
    "SW",
    "GR_ROLL_MEAN",
    "GR_ROLL_STD",
    "LOG10_RESD_ROLL_MEAN",
    "GR_GRAD",
)


def clean_well_curves(parsed_well: ParsedWell, config: PipelineConfig | None = None) -> pd.DataFrame:
    """Clean one well's curve table and engineer petrophysical & vertical-texture features."""
    cfg = config or PipelineConfig()
    df = parsed_well.raw_df.copy()
    df = df.sort_values("DEPT").reset_index(drop=True)

    # Ensure core columns exist
    for col in ("GR", "RESD", "RHOB", "NPHI", "SP", "CALI"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Replace out-of-range sensor spikes with NaN before bounded interpolation
    for col, (lo, hi) in CURVE_VALID_RANGES.items():
        if col in df.columns:
            mask_oob = (df[col] < lo) | (df[col] > hi)
            df.loc[mask_oob, col] = np.nan

    # Interpolate internal gaps linearly within this single well, then edge-fill
    for col in ("GR", "RESD", "RHOB", "NPHI", "SP", "CALI"):
        if df[col].notna().any():
            df[col] = df[col].interpolate(method="linear", limit_direction="both")
        else:
            # Sensible regional fallback if an entire curve was absent
            defaults = {"GR": 70.0, "RESD": 10.0, "RHOB": 2.25, "NPHI": 0.32, "SP": -25.0, "CALI": 210.0}
            df[col] = defaults[col]

    # Petrophysical calculations
    df["LOG10_RESD"] = np.log10(np.clip(df["RESD"], 0.2, 2000.0))
    df["VSH"] = np.clip((df["GR"] - cfg.gr_clean_sand) / (cfg.gr_shale - cfg.gr_clean_sand), 0.0, 1.0)
    df["PHID"] = np.clip((cfg.rho_matrix - df["RHOB"]) / (cfg.rho_matrix - cfg.rho_fluid), 0.01, 0.50)

    # Effective porosity from density-neutron average reduced for shale content
    phi_total = np.clip(0.5 * (df["PHID"] + np.clip(df["NPHI"], 0.0, 0.55)), 0.01, 0.50)
    df["PHIE"] = np.clip(phi_total * (1.0 - 0.35 * df["VSH"]), 0.01, 0.45)

    # Density-Neutron separation (strong carbonate vs shale vs sand discriminator)
    df["DN_SEP"] = df["NPHI"] - df["PHID"]

    # Archie water saturation (Athabasca McMurray typical formation water Rw ~ 0.25 ohm-m, a=1, m=2, n=2)
    rw = 0.25
    sw_sq = rw / (np.clip(df["PHIE"], 0.03, 0.45) ** 2 * np.clip(df["RESD"], 0.2, 2000.0))
    df["SW"] = np.clip(np.sqrt(sw_sq), 0.05, 1.0)

    # Vertical stratigraphic texture features computed strictly within this well
    df["GR_ROLL_MEAN"] = df["GR"].rolling(window=5, min_periods=1, center=True).mean()
    df["GR_ROLL_STD"] = df["GR"].rolling(window=5, min_periods=1, center=True).std().fillna(0.0)
    df["LOG10_RESD_ROLL_MEAN"] = df["LOG10_RESD"].rolling(window=5, min_periods=1, center=True).mean()
    df["GR_GRAD"] = df["GR"].diff().fillna(0.0)

    df["UWI"] = parsed_well.header["uwi"]
    return df


def build_cleaned_curve_table(
    parsed_wells: list[ParsedWell], config: PipelineConfig | None = None
) -> pd.DataFrame:
    """Concatenate cleaned petrophysical tables across all parsed wells."""
    frames = [clean_well_curves(pw, config=config) for pw in parsed_wells]
    return pd.concat(frames, ignore_index=True)


def compute_net_pay_summary(
    predictions_df: pd.DataFrame,
    picks_df: pd.DataFrame,
    config: PipelineConfig | None = None,
) -> pd.DataFrame:
    """Compute per-well McMurray-Wabiskaw gross thickness, net sand, and net pay."""
    cfg = config or PipelineConfig()
    rows: list[dict[str, object]] = []

    for uwi, well_df in predictions_df.groupby("UWI", sort=True):
        wdf = well_df.sort_values("DEPT")
        depths = wdf["DEPT"].to_numpy()
        step_m = float(np.median(np.diff(depths))) if len(depths) > 1 else 0.5

        # Restrict reservoir evaluation to Wabiskaw + McMurray interval when picks exist
        wpicks = picks_df[picks_df["uwi"] == uwi] if not picks_df.empty else pd.DataFrame()
        wab_pick = wpicks[wpicks["formation_name"].str.lower().str.contains("wabiskaw")]
        dev_pick = wpicks[wpicks["formation_name"].str.lower().str.contains("devonian")]

        if not wab_pick.empty and not dev_pick.empty:
            top_m = float(wab_pick["top_depth_m"].iloc[0])
            base_m = float(dev_pick["top_depth_m"].iloc[0])
            zone = wdf[(wdf["DEPT"] >= top_m) & (wdf["DEPT"] < base_m)]
        else:
            zone = wdf[wdf["predicted_lithology"] != "Carbonate / Basement"]

        if zone.empty:
            zone = wdf

        gross_m = round(len(zone) * step_m, 2)
        is_sand = (zone["VSH"] <= cfg.vsh_cutoff) & (
            zone["predicted_lithology"].isin(["Oil Sand", "Water Sand", "IHS / Shaly Sand"])
        )
        is_pay = zone["is_net_pay"].astype(bool)

        net_sand_m = round(float(is_sand.sum()) * step_m, 2)
        net_pay_m = round(float(is_pay.sum()) * step_m, 2)
        ntg = round(float(np.clip(net_pay_m / max(gross_m, 0.1), 0.0, 1.0)), 4)

        pay_zone = zone[is_pay] if is_pay.any() else zone
        dominant_lith = (
            str(zone["predicted_lithology"].mode().iloc[0]) if not zone.empty else "Unknown"
        )

        rows.append(
            {
                "uwi": uwi,
                "formation_name": "McMurray-Wabiskaw",
                "gross_thickness_m": gross_m,
                "net_sand_m": net_sand_m,
                "net_pay_m": net_pay_m,
                "net_to_gross": ntg,
                "avg_porosity": round(float(pay_zone["PHIE"].mean()), 4),
                "avg_vshale": round(float(pay_zone["VSH"].mean()), 4),
                "avg_sw": round(float(pay_zone["SW"].mean()), 4),
                "dominant_lithology": dominant_lith,
            }
        )

    return pd.DataFrame(rows)
