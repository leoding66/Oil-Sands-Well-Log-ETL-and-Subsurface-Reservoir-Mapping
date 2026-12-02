"""End-to-end and unit tests for Alberta Oil Sands Well Log QA & Lithology Mapper."""

from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import openpyxl
import pytest

from oilsands_qa.cli import run_full_pipeline
from oilsands_qa.config import PipelineConfig
from oilsands_qa.data.ags_loader import load_core_lithology, load_stratigraphic_picks
from oilsands_qa.data.synthetic_las import generate_athabasca_dataset
from oilsands_qa.db.database import PostgresRepository
from oilsands_qa.ml.lithology import train_and_predict_lithology
from oilsands_qa.ml.petrophysics import build_cleaned_curve_table, compute_net_pay_summary
from oilsands_qa.qa.parser import load_las_project
from oilsands_qa.qa.quality import run_project_qa
from oilsands_qa.reporting.excel_report import export_qa_excel_report
from oilsands_qa.viz.maps import create_alberta_net_pay_map
from oilsands_qa.viz.well_plots import (
    plot_ml_diagnostics,
    plot_multitrack_well_log,
    plot_stratigraphic_cross_section,
)


def _postgres_reachable(db_url: str) -> bool:
    try:
        repo = PostgresRepository(database_url=db_url)
        repo.test_connection()
        repo.dispose()
        return True
    except Exception:
        return False


def test_las_parsing_welly_qa_and_ml_pipeline(tmp_path: Path) -> None:
    """Verify LAS generation, lasio/welly parsing, welly.quality flags, and GroupKFold ML."""
    las_dir = tmp_path / "las"
    picks_file = tmp_path / "stratigraphic_picks.csv"
    core_file = tmp_path / "core_lithology.csv"

    gen = generate_athabasca_dataset(
        las_dir=las_dir,
        picks_file=picks_file,
        core_lithology_file=core_file,
        n_wells=24,
        seed=42,
    )
    assert gen["well_count"] == 24
    assert len(list(las_dir.glob("*.las"))) == 24

    parsed_wells, welly_project = load_las_project(las_dir)
    assert len(parsed_wells) == 24
    assert len(welly_project) == 24

    qa_results = run_project_qa(parsed_wells)
    statuses = {r.qa_status for r in qa_results}
    assert {"PASS", "WARN", "FAIL"}.issubset(statuses)

    # Confirm all 4 target QA defect types were caught
    failed_checks = {
        f["check_name"]
        for r in qa_results
        for f in r.qa_flags
        if not f["passed"]
    }
    assert "missing_data_gaps" in failed_checks
    assert "no_flatline_values" in failed_checks
    assert "physical_range_spikes" in failed_checks
    assert "unit_consistency" in failed_checks

    # Petrophysics + leak-free GroupKFold ML
    picks_df = load_stratigraphic_picks(picks_file)
    core_df = load_core_lithology(core_file)
    curves_df = build_cleaned_curve_table(parsed_wells)

    ml_res = train_and_predict_lithology(
        curves_df=curves_df,
        core_lithology_df=core_df,
        save_dir=tmp_path / "models",
    )
    assert ml_res.cv_metrics["overall_accuracy"] >= 0.88
    assert ml_res.cv_metrics["overall_macro_f1"] >= 0.85
    assert (tmp_path / "models" / "lithology_rf_groupkfold.joblib").exists()

    net_pay_df = compute_net_pay_summary(ml_res.predictions_df, picks_df)
    assert len(net_pay_df) == 24
    assert (net_pay_df["net_pay_m"] > 0).any()

    # Visualizations & GeoPandas export
    meta_df = (
        ml_res.predictions_df.merge(
            gpd.pd.DataFrame([pw.header for pw in parsed_wells])[["uwi", "well_name", "latitude", "longitude", "kb_elev_m", "qa_status", "completeness_pct"]],
            left_on="UWI",
            right_on="uwi",
        )
        .rename(columns={"DEPT": "depth_m", "GR": "gr_gapi", "RESD": "res_ohmm", "RHOB": "rhob_gcc", "NPHI": "nphi_vv"})
    )
    top_uwi = str(net_pay_df.sort_values("net_pay_m", ascending=False).iloc[0]["uwi"])
    log_png = plot_multitrack_well_log(
        meta_df[meta_df["uwi"] == top_uwi], picks_df, tmp_path / "well_log.png"
    )
    xsec_png = plot_stratigraphic_cross_section(meta_df, picks_df, tmp_path / "xsec.png")
    ml_png = plot_ml_diagnostics(
        ml_res.confusion_matrix_df, ml_res.feature_importances, ml_res.cv_metrics, tmp_path / "ml.png"
    )
    assert log_png.stat().st_size > 10_000
    assert xsec_png.stat().st_size > 10_000
    assert ml_png.stat().st_size > 10_000

    geo_df = net_pay_df.merge(
        gpd.pd.DataFrame([pw.header for pw in parsed_wells])[
            ["uwi", "well_name", "latitude", "longitude", "kb_elev_m", "qa_status", "completeness_pct"]
        ],
        on="uwi",
    )
    map_out = create_alberta_net_pay_map(geo_df, tmp_path / "map.png", tmp_path / "gis")
    assert map_out["map_figure"].stat().st_size > 20_000
    gdf = gpd.read_file(map_out["wells_geojson"])
    assert len(gdf) == 24


def test_full_postgres_end_to_end(tmp_path: Path) -> None:
    """Run full pipeline end-to-end against live PostgreSQL and verify Excel + GIS outputs."""
    db_url = os.getenv("DATABASE_URL", PipelineConfig().database_url)
    if not _postgres_reachable(db_url):
        pytest.skip(f"PostgreSQL not reachable at {db_url}")

    cfg = PipelineConfig(
        las_dir=tmp_path / "las",
        picks_file=tmp_path / "stratigraphic_picks.csv",
        core_lithology_file=tmp_path / "core_lithology.csv",
        output_dir=tmp_path / "outputs",
        database_url=db_url,
    )
    result = run_full_pipeline(cfg, generate_if_missing=True, n_wells=24)

    assert result["well_count"] == 24
    assert result["excel_report"].exists()
    assert result["net_pay_map_figure"].exists()
    assert result["cross_section_figure"].exists()
    assert result["wells_geojson"].exists()

    wb = openpyxl.load_workbook(result["excel_report"])
    expected_sheets = {
        "Executive Summary",
        "Flagged Wells",
        "All Wells QA Summary",
        "QA Check Details",
        "Missing Depth Matrix",
        "Net Pay Summary",
    }
    assert expected_sheets.issubset(set(wb.sheetnames))
