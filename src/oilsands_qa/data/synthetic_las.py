"""Generate realistic Athabasca Oil Sands .LAS 2.0 well logs, picks, and core labels.

Models the McMurray Formation / Wabiskaw Member across Townships 87-96,
Ranges 6-13 W4M (Fort McMurray region, Alberta), including realistic
channel-fairway bitumen pay variations and intentional QA defects for
automated exception testing.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import lasio
import numpy as np
import pandas as pd


def _channel_pay_factor(lat: float, lon: float) -> float:
    """Smooth NNW-SSE McMurray fluvial-estuarine channel fairway trend (0.15 to 1.0)."""
    # Channel axis passes near (-111.55, 56.72) trending NNW toward (-111.72, 57.28)
    lon_axis = -111.55 - 0.30 * (lat - 56.72)
    dist_deg = abs(lon - lon_axis)
    # Primary fairway + secondary tributary lobe on east flank
    primary = np.exp(-((dist_deg / 0.24) ** 2))
    tributary = 0.55 * np.exp(-(((lon - (-111.12)) / 0.16) ** 2 + ((lat - 57.05) / 0.22) ** 2))
    return float(np.clip(0.18 + 0.82 * max(primary, tributary), 0.18, 1.0))


def _generate_well_specs(n_wells: int = 24, seed: int = 42) -> list[dict[str, Any]]:
    """Create 24 spatially distributed Athabasca Oil Sands wells with DLS UWIs."""
    rng = np.random.default_rng(seed)

    # Structured 6x4 jittered grid spanning Fort McMurray / Athabasca Oil Sands Area
    lats_grid = np.linspace(56.58, 57.32, 4)
    lons_grid = np.linspace(-112.05, -110.92, 6)
    coords: list[tuple[float, float]] = []
    for lat in lats_grid:
        for lon in lons_grid:
            coords.append(
                (
                    round(float(lat + rng.uniform(-0.045, 0.045)), 5),
                    round(float(lon + rng.uniform(-0.055, 0.055)), 5),
                )
            )
    coords = coords[:n_wells]

    operators = [
        "SUNCOR ENERGY INC.",
        "CANADIAN NATURAL RESOURCES LTD.",
        "CENOVUS ENERGY INC.",
        "IMPERIAL OIL RESOURCES LTD.",
        "ATHABASCA OIL CORP.",
    ]

    # Deliberate QA anomaly assignments for 7 wells so QA reporting catches real issues
    anomaly_plan: dict[int, list[str]] = {
        2: ["high_nan_gap"],
        5: ["flatline_gr"],
        9: ["sensor_spikes"],
        12: ["unit_mismatch_resd", "unit_mismatch_nphi"],
        15: ["moderate_nan_gap", "alias_ild"],
        18: ["sensor_spikes", "high_nan_gap"],
        21: ["unit_mismatch_rhob", "alias_ild"],
    }

    specs: list[dict[str, Any]] = []
    base_date = date(2016, 1, 15)
    for idx, (lat, lon) in enumerate(coords):
        twp = int(np.clip(round(87 + (lat - 56.55) * 11.5), 86, 97))
        rge = int(np.clip(round(13 - (lon + 112.10) * 5.8), 5, 14))
        sec = int(rng.integers(1, 37))
        lsd = int(rng.integers(1, 17))
        uwi = f"100/{lsd:02d}-{sec:02d}-{twp:03d}-{rge:02d}W4/00"
        well_name = f"ATHABASCA {lsd:02d}-{sec:02d}-{twp:03d}-{rge:02d}W4"

        # Regional SW structural dip + gentle topography
        kb_elev = round(float(310.0 + 45.0 * (lon + 111.5) - 20.0 * (lat - 57.0) + rng.normal(0, 6)), 1)
        wabiskaw_top = round(float(145.0 - 28.0 * (lon + 111.5) - 18.0 * (lat - 56.9) + rng.normal(0, 3.5)), 1)
        wabiskaw_thick = round(float(rng.uniform(7.0, 12.0)), 1)
        mcmurray_top = round(wabiskaw_top + wabiskaw_thick, 1)

        pay_factor = _channel_pay_factor(lat, lon)
        mcmurray_thick = round(float(34.0 + 36.0 * pay_factor + rng.normal(0, 3.0)), 1)
        devonian_top = round(mcmurray_top + mcmurray_thick, 1)

        specs.append(
            {
                "index": idx,
                "uwi": uwi,
                "well_name": well_name,
                "operator": operators[idx % len(operators)],
                "latitude": lat,
                "longitude": lon,
                "kb_elev_m": kb_elev,
                "start_depth_m": round(wabiskaw_top - 30.0, 1),
                "stop_depth_m": round(devonian_top + 25.0, 1),
                "step_m": 0.5,
                "log_date": (base_date + timedelta(days=int(idx * 47 + rng.integers(0, 25)))).isoformat(),
                "clearwater_top": round(wabiskaw_top - 30.0, 1),
                "wabiskaw_top": wabiskaw_top,
                "mcmurray_top": mcmurray_top,
                "devonian_top": devonian_top,
                "pay_factor": pay_factor,
                "has_core": idx < 16,  # 16 cored wells (~67%) for GroupKFold training
                "anomalies": anomaly_plan.get(idx, []),
            }
        )
    return specs


def _simulate_well_curves(
    spec: dict[str, Any], rng: np.random.Generator
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Simulate petrophysically coherent wireline curves and ground-truth lithology."""
    depths = np.arange(spec["start_depth_m"], spec["stop_depth_m"] + 1e-6, spec["step_m"])
    n = len(depths)

    wab_top = spec["wabiskaw_top"]
    mcm_top = spec["mcmurray_top"]
    dev_top = spec["devonian_top"]
    mcm_thick = dev_top - mcm_top
    pay_factor = spec["pay_factor"]

    # Partition McMurray internally into Upper (IHS/shale), Middle (bitumen channel), Lower (basal water/oil)
    oil_top = mcm_top + mcm_thick * (0.12 + 0.25 * (1.0 - pay_factor))
    oil_base = mcm_top + mcm_thick * (0.58 + 0.34 * pay_factor)
    water_base = dev_top - rng.uniform(1.5, 4.0)

    lithology = np.empty(n, dtype=object)
    gr = np.zeros(n)
    resd = np.zeros(n)
    rhob = np.zeros(n)
    nphi = np.zeros(n)
    sp = np.zeros(n)
    cali = np.zeros(n)

    # Correlated bed-scale variability so logs look smooth and realistic
    bed_noise = np.convolve(rng.normal(0, 1, n + 4), np.ones(5) / 5.0, mode="valid")

    for i, d in enumerate(depths):
        bn = bed_noise[i]
        if d < wab_top:
            lith = "Shale / Mudstone"
        elif d < mcm_top:
            # Wabiskaw Member: glauconitic shaly sand / thin bitumen pay at base
            if d > mcm_top - 3.5 and pay_factor > 0.55:
                lith = "Oil Sand"
            elif d > wab_top + 2.5:
                lith = "IHS / Shaly Sand"
            else:
                lith = "Shale / Mudstone"
        elif d < dev_top:
            # McMurray Formation
            if oil_top <= d <= oil_base:
                # Occasional thin mud drape / IHS interbed inside channel
                if bn > 1.35 and pay_factor < 0.85:
                    lith = "IHS / Shaly Sand"
                else:
                    lith = "Oil Sand"
            elif d < oil_top:
                lith = "IHS / Shaly Sand" if bn < 0.75 else "Shale / Mudstone"
            elif d < water_base:
                lith = "Water Sand" if pay_factor < 0.78 else "Oil Sand"
            else:
                lith = "Water Sand"
        else:
            lith = "Carbonate / Basement"

        lithology[i] = lith

        if lith == "Oil Sand":
            gr[i] = np.clip(28.0 + 7.5 * bn + rng.normal(0, 3.0), 14.0, 46.0)
            resd[i] = np.clip(np.exp(np.log(55.0 * (0.4 + pay_factor)) + 0.45 * bn + rng.normal(0, 0.2)), 14.0, 320.0)
            rhob[i] = np.clip(2.07 + 0.04 * bn + rng.normal(0, 0.025), 1.96, 2.20)
            nphi[i] = np.clip(0.32 - 0.015 * bn + rng.normal(0, 0.015), 0.25, 0.39)
            sp[i] = -55.0 + rng.normal(0, 6.0)
            cali[i] = 205.0 + rng.normal(0, 5.0)
        elif lith == "Water Sand":
            gr[i] = np.clip(32.0 + 7.0 * bn + rng.normal(0, 3.5), 16.0, 48.0)
            resd[i] = np.clip(np.exp(np.log(3.4) + 0.25 * bn + rng.normal(0, 0.18)), 1.2, 7.5)
            rhob[i] = np.clip(2.12 + 0.04 * bn + rng.normal(0, 0.025), 2.00, 2.25)
            nphi[i] = np.clip(0.33 + 0.015 * bn + rng.normal(0, 0.015), 0.27, 0.40)
            sp[i] = -60.0 + rng.normal(0, 6.0)
            cali[i] = 208.0 + rng.normal(0, 5.0)
        elif lith == "IHS / Shaly Sand":
            gr[i] = np.clip(64.0 + 11.0 * bn + rng.normal(0, 4.5), 45.0, 86.0)
            resd[i] = np.clip(np.exp(np.log(10.5) + 0.35 * bn + rng.normal(0, 0.22)), 4.0, 30.0)
            rhob[i] = np.clip(2.26 + 0.05 * bn + rng.normal(0, 0.025), 2.15, 2.40)
            nphi[i] = np.clip(0.36 + 0.02 * bn + rng.normal(0, 0.015), 0.29, 0.43)
            sp[i] = -28.0 + rng.normal(0, 5.0)
            cali[i] = 218.0 + rng.normal(0, 7.0)
        elif lith == "Shale / Mudstone":
            gr[i] = np.clip(110.0 + 14.0 * bn + rng.normal(0, 6.0), 86.0, 152.0)
            resd[i] = np.clip(np.exp(np.log(2.8) + 0.22 * bn + rng.normal(0, 0.15)), 1.1, 6.0)
            rhob[i] = np.clip(2.44 + 0.045 * bn + rng.normal(0, 0.025), 2.33, 2.58)
            nphi[i] = np.clip(0.43 + 0.02 * bn + rng.normal(0, 0.015), 0.37, 0.52)
            sp[i] = -5.0 + rng.normal(0, 4.0)
            cali[i] = 235.0 + rng.normal(0, 10.0)
        else:  # Carbonate / Basement (Devonian Waterways)
            gr[i] = np.clip(24.0 + 6.0 * bn + rng.normal(0, 3.0), 10.0, 40.0)
            resd[i] = np.clip(np.exp(np.log(85.0) + 0.35 * bn + rng.normal(0, 0.2)), 25.0, 260.0)
            rhob[i] = np.clip(2.65 + 0.03 * bn + rng.normal(0, 0.02), 2.56, 2.75)
            nphi[i] = np.clip(0.07 + 0.015 * bn + rng.normal(0, 0.012), 0.02, 0.13)
            sp[i] = -10.0 + rng.normal(0, 5.0)
            cali[i] = 200.0 + rng.normal(0, 4.0)

    df = pd.DataFrame(
        {
            "DEPT": np.round(depths, 2),
            "GR": np.round(gr, 2),
            "RESD": np.round(resd, 3),
            "RHOB": np.round(rhob, 4),
            "NPHI": np.round(nphi, 4),
            "SP": np.round(sp, 2),
            "CALI": np.round(cali, 2),
            "LITHOLOGY": lithology,
        }
    )

    # Inject controlled QA anomalies after ground-truth generation
    anomalies = spec["anomalies"]
    if "high_nan_gap" in anomalies:
        gap_start = int(n * 0.25)
        gap_end = int(n * 0.44)
        df.loc[gap_start:gap_end, "GR"] = np.nan
        df.loc[gap_start : int(n * 0.39), "RHOB"] = np.nan
    if "moderate_nan_gap" in anomalies:
        gap_start = int(n * 0.52)
        gap_end = int(n * 0.60)
        df.loc[gap_start:gap_end, "NPHI"] = np.nan
    if "flatline_gr" in anomalies:
        flat_start = int(n * 0.35)
        df.loc[flat_start : flat_start + 28, "GR"] = 72.5
    if "sensor_spikes" in anomalies:
        spike_idx = [int(n * 0.18), int(n * 0.48), int(n * 0.72)]
        df.loc[spike_idx[0], "GR"] = -24.5
        df.loc[spike_idx[1], "RHOB"] = 3.85
        df.loc[spike_idx[2], "RESD"] = 3500.0

    picks = [
        {
            "uwi": spec["uwi"],
            "formation_name": "Clearwater",
            "top_depth_m": spec["clearwater_top"],
            "base_depth_m": spec["wabiskaw_top"],
            "source": "AGS_SPE006",
        },
        {
            "uwi": spec["uwi"],
            "formation_name": "Wabiskaw",
            "top_depth_m": spec["wabiskaw_top"],
            "base_depth_m": spec["mcmurray_top"],
            "source": "AGS_SPE006",
        },
        {
            "uwi": spec["uwi"],
            "formation_name": "McMurray",
            "top_depth_m": spec["mcmurray_top"],
            "base_depth_m": spec["devonian_top"],
            "source": "AGS_SPE006",
        },
        {
            "uwi": spec["uwi"],
            "formation_name": "Devonian_Waterways",
            "top_depth_m": spec["devonian_top"],
            "base_depth_m": spec["stop_depth_m"],
            "source": "AGS_SPE006",
        },
    ]
    return df, picks


def _write_las_file(spec: dict[str, Any], df: pd.DataFrame, out_path: Path) -> None:
    """Serialize a well's metadata and curves to a compliant LAS 2.0 file using lasio."""
    las = lasio.LASFile()
    las.well.STRT = lasio.HeaderItem("STRT", unit="M", value=spec["start_depth_m"], descr="START DEPTH")
    las.well.STOP = lasio.HeaderItem("STOP", unit="M", value=spec["stop_depth_m"], descr="STOP DEPTH")
    las.well.STEP = lasio.HeaderItem("STEP", unit="M", value=spec["step_m"], descr="STEP")
    las.well.NULL = lasio.HeaderItem("NULL", unit="", value=-999.25, descr="NULL VALUE")
    las.well.COMP = lasio.HeaderItem("COMP", value=spec["operator"], descr="COMPANY")
    las.well.WELL = lasio.HeaderItem("WELL", value=spec["well_name"], descr="WELL")
    las.well.FLD = lasio.HeaderItem("FLD", value="ATHABASCA OIL SANDS", descr="FIELD")
    las.well.PROV = lasio.HeaderItem("PROV", value="ALBERTA", descr="PROVINCE")
    las.well.CTRY = lasio.HeaderItem("CTRY", value="CANADA", descr="COUNTRY")
    las.well.DATE = lasio.HeaderItem("DATE", value=spec["log_date"], descr="LOG DATE")
    las.well.UWI = lasio.HeaderItem("UWI", value=spec["uwi"], descr="UNIQUE WELL ID")
    las.well.LATI = lasio.HeaderItem("LATI", unit="DEG", value=spec["latitude"], descr="SURFACE LATITUDE")
    las.well.LONG = lasio.HeaderItem("LONG", unit="DEG", value=spec["longitude"], descr="SURFACE LONGITUDE")
    las.params.EKB = lasio.HeaderItem("EKB", unit="M", value=spec["kb_elev_m"], descr="KELLY BUSHING ELEV")

    anomalies = spec["anomalies"]
    res_mnemonic = "ILD" if "alias_ild" in anomalies else "RESD"
    res_unit = "OHM" if "unit_mismatch_resd" in anomalies else "OHMM"
    rhob_unit = "KG/M3" if "unit_mismatch_rhob" in anomalies else "G/C3"
    nphi_unit = "PCT" if "unit_mismatch_nphi" in anomalies else "V/V"

    las.append_curve("DEPT", df["DEPT"].to_numpy(), unit="M", descr="Measured Depth")
    las.append_curve("GR", df["GR"].to_numpy(), unit="GAPI", descr="Gamma Ray")
    las.append_curve(res_mnemonic, df["RESD"].to_numpy(), unit=res_unit, descr="Deep Resistivity")
    las.append_curve("RHOB", df["RHOB"].to_numpy(), unit=rhob_unit, descr="Bulk Density")
    las.append_curve("NPHI", df["NPHI"].to_numpy(), unit=nphi_unit, descr="Neutron Porosity")
    las.append_curve("SP", df["SP"].to_numpy(), unit="MV", descr="Spontaneous Potential")
    las.append_curve("CALI", df["CALI"].to_numpy(), unit="MM", descr="Caliper")

    las.write(str(out_path), version=2.0)


def generate_athabasca_dataset(
    las_dir: Path,
    picks_file: Path,
    core_lithology_file: Path,
    n_wells: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate the full Athabasca Oil Sands .LAS dataset + picks + core lithology CSVs."""
    las_dir.mkdir(parents=True, exist_ok=True)
    picks_file.parent.mkdir(parents=True, exist_ok=True)
    core_lithology_file.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    specs = _generate_well_specs(n_wells=n_wells, seed=seed)

    all_picks: list[dict[str, Any]] = []
    core_rows: list[pd.DataFrame] = []
    written_files: list[Path] = []

    for spec in specs:
        df, picks = _simulate_well_curves(spec, rng)
        safe_uwi = spec["uwi"].replace("/", "_")
        las_path = las_dir / f"{safe_uwi}.las"
        _write_las_file(spec, df, las_path)
        written_files.append(las_path)
        all_picks.extend(picks)

        if spec["has_core"]:
            core_df = pd.DataFrame(
                {
                    "uwi": spec["uwi"],
                    "depth_m": df["DEPT"],
                    "lithology": df["LITHOLOGY"],
                }
            )
            core_rows.append(core_df)

    picks_df = pd.DataFrame(all_picks)
    picks_df.to_csv(picks_file, index=False)

    core_all_df = pd.concat(core_rows, ignore_index=True)
    core_all_df.to_csv(core_lithology_file, index=False)

    return {
        "las_files": written_files,
        "well_count": len(specs),
        "cored_well_count": sum(1 for s in specs if s["has_core"]),
        "picks_file": picks_file,
        "core_lithology_file": core_lithology_file,
    }
