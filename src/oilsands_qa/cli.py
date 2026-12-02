"""Command-line interface for the Alberta Oil Sands Well Log QA & Lithology Mapper."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

# Ensure Matplotlib cache is always writable even in restricted environments
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".mplcache"))

from oilsands_qa.config import PipelineConfig
from oilsands_qa.data.ags_loader import (
    AGS_DATA_SOURCES,
    load_core_lithology,
    load_stratigraphic_picks,
)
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


def run_full_pipeline(
    config: PipelineConfig,
    generate_if_missing: bool = True,
    n_wells: int = 24,
) -> dict[str, Any]:
    """Execute the complete LAS -> welly QA -> PostgreSQL -> GroupKFold ML -> Excel/Maps pipeline."""
    config.ensure_directories()

    # 1. Ensure input .LAS files exist (generate realistic Athabasca dataset if directory is empty)
    existing_las = [
        p for p in config.las_dir.iterdir() if p.is_file() and p.suffix.lower() == ".las"
    ]
    if not existing_las:
        if not generate_if_missing:
            raise FileNotFoundError(f"No .LAS files found in {config.las_dir}")
        print(f"[1/7] Generating {n_wells}-well Athabasca Oil Sands .LAS dataset in {config.las_dir} ...")
        generate_athabasca_dataset(
            las_dir=config.las_dir,
            picks_file=config.picks_file,
            core_lithology_file=config.core_lithology_file,
            n_wells=n_wells,
        )
    else:
        print(f"[1/7] Found {len(existing_las)} .LAS files in {config.las_dir}")

    # 2. Parse .LAS files via lasio and build welly.Project
    print("[2/7] Parsing .LAS files with lasio & loading welly.Project ...")
    parsed_wells, welly_project = load_las_project(config.las_dir)
    print(f"      Loaded {len(parsed_wells)} wells into welly.Project ({len(welly_project)} wells)")

    # 3. Automated QA via welly.quality
    print("[3/7] Running automated wireline QA checks (welly.quality) ...")
    qa_results = run_project_qa(parsed_wells, config=config)
    status_counts = {
        s: sum(1 for r in qa_results if r.qa_status == s) for s in ("PASS", "WARN", "FAIL")
    }
    print(f"      QA Results -> PASS: {status_counts['PASS']}, WARN: {status_counts['WARN']}, FAIL: {status_counts['FAIL']}")

    # 4. Load stratigraphic picks & core lithology labels (AGS SPE 006 / Open Alberta format)
    picks_df = load_stratigraphic_picks(config.picks_file)
    core_df = load_core_lithology(config.core_lithology_file)

    # 5. Clean curves, compute petrophysics, train GroupKFold Random Forest & compute net pay
    print("[4/7] Engineering petrophysics & training GroupKFold Random Forest lithology classifier ...")
    cleaned_curves_df = build_cleaned_curve_table(parsed_wells, config=config)
    ml_result = train_and_predict_lithology(
        curves_df=cleaned_curves_df,
        core_lithology_df=core_df,
        config=config,
        save_dir=config.models_dir,
    )
    print(
        f"      GroupKFold Held-Out Well Metrics -> "
        f"Accuracy: {ml_result.cv_metrics['overall_accuracy']:.4f}, "
        f"Macro F1: {ml_result.cv_metrics['overall_macro_f1']:.4f}, "
        f"Weighted F1: {ml_result.cv_metrics['overall_weighted_f1']:.4f}"
    )

    net_pay_df = compute_net_pay_summary(ml_result.predictions_df, picks_df, config=config)

    # 6. Persist everything to PostgreSQL and query back through normalized SQL views
    print(f"[5/7] Connecting to PostgreSQL & persisting schema + analytical tables ...")
    repo = PostgresRepository(database_url=config.database_url, schema_path=config.schema_sql_path)
    try:
        pg_version = repo.test_connection()
        print(f"      Connected: {pg_version.split(',')[0]}")
        repo.initialize_schema()
        uwi_to_id = repo.upsert_wells_and_qa(parsed_wells, qa_results)
        n_picks = repo.upsert_stratigraphic_picks(picks_df, uwi_to_id)
        n_preds = repo.upsert_lithology_predictions(ml_result.predictions_df, uwi_to_id)
        n_pay = repo.upsert_net_pay_summary(net_pay_df, uwi_to_id)
        print(
            f"      Stored {len(uwi_to_id)} wells, {n_picks} picks, "
            f"{n_preds} lithology rows, {n_pay} net-pay summaries in PostgreSQL."
        )

        # Pull analytical tables directly from PostgreSQL views for reporting & mapping
        db_qa_summary = repo.fetch_qa_exception_summary()
        db_qa_flags = repo.fetch_qa_flags()
        db_curve_comp = repo.fetch_curve_completeness()
        db_net_pay_geo = repo.fetch_well_net_pay_geo()
        db_predictions = repo.fetch_lithology_predictions()
        db_picks = repo.fetch_stratigraphic_picks()
    finally:
        repo.dispose()

    # 7. Export Excel QA Exception Report (.xlsx)
    print("[6/7] Exporting formatted Excel QA Exception Report (.xlsx) ...")
    excel_path = export_qa_excel_report(
        output_path=config.reports_dir / "well_log_qa_report.xlsx",
        qa_summary_df=db_qa_summary,
        qa_flags_df=db_qa_flags,
        curve_completeness_df=db_curve_comp,
        net_pay_df=db_net_pay_geo,
        cv_metrics=ml_result.cv_metrics,
    )
    print(f"      Saved Excel report: {excel_path}")

    # 8. Generate Matplotlib & GeoPandas Subsurface Visualizations
    print("[7/7] Rendering Matplotlib wireline logs, cross-section & GeoPandas net-pay contour map ...")
    top_pay_uwi = str(db_net_pay_geo.iloc[0]["uwi"])
    top_well_df = db_predictions[db_predictions["uwi"] == top_pay_uwi]
    safe_top = top_pay_uwi.replace("/", "_")
    top_log_fig = plot_multitrack_well_log(
        well_df=top_well_df,
        picks_df=db_picks,
        output_path=config.figures_dir / f"well_log_{safe_top}_top_pay.png",
    )

    # Also plot a QA-flagged well if present
    flagged_fig = None
    flagged_rows = db_qa_summary[db_qa_summary["qa_status"] == "FAIL"]
    if not flagged_rows.empty:
        flagged_uwi = str(flagged_rows.iloc[0]["uwi"])
        flagged_df = db_predictions[db_predictions["uwi"] == flagged_uwi]
        safe_flagged = flagged_uwi.replace("/", "_")
        flagged_fig = plot_multitrack_well_log(
            well_df=flagged_df,
            picks_df=db_picks,
            output_path=config.figures_dir / f"well_log_{safe_flagged}_qa_flagged.png",
        )

    xsec_fig = plot_stratigraphic_cross_section(
        predictions_df=db_predictions,
        picks_df=db_picks,
        output_path=config.figures_dir / "stratigraphic_cross_section.png",
    )

    ml_fig = plot_ml_diagnostics(
        confusion_df=ml_result.confusion_matrix_df,
        feature_importances_df=ml_result.feature_importances,
        cv_metrics=ml_result.cv_metrics,
        output_path=config.figures_dir / "ml_groupkfold_diagnostics.png",
    )

    map_outputs = create_alberta_net_pay_map(
        well_net_pay_df=db_net_pay_geo,
        figure_path=config.figures_dir / "alberta_net_pay_map.png",
        gis_dir=config.gis_dir,
    )

    print("Pipeline complete!")
    return {
        "well_count": len(parsed_wells),
        "qa_status_counts": status_counts,
        "cv_metrics": ml_result.cv_metrics,
        "excel_report": excel_path,
        "top_well_log_figure": top_log_fig,
        "flagged_well_log_figure": flagged_fig,
        "cross_section_figure": xsec_fig,
        "ml_diagnostics_figure": ml_fig,
        "net_pay_map_figure": map_outputs["map_figure"],
        "wells_geojson": map_outputs["wells_geojson"],
    }


def _print_data_sources() -> None:
    print("Public Alberta Oil Sands Data Sources:")
    print("=" * 72)
    for key, info in AGS_DATA_SOURCES.items():
        print(f"\n[{key}] {info['title']}")
        print(f"  URL: {info['portal_url']}")
        print(f"  Info: {info['description']}")
    print("\nTo run with your downloaded files:")
    print(
        "  python run_pipeline.py run-all "
        "--las-dir path/to/las_folder "
        "--picks-file path/to/stratigraphic_picks.csv "
        "--core-file path/to/core_lithology.csv"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oilsands-qa",
        description="Alberta Oil Sands Well Log QA & Subsurface Lithology Mapper",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-sample", help="Generate realistic Athabasca .LAS 2.0 sample dataset")
    p_gen.add_argument("--n-wells", type=int, default=24, help="Number of synthetic Athabasca wells")
    p_gen.add_argument("--seed", type=int, default=42, help="Random seed")

    p_run = sub.add_parser("run-all", help="Run full QA, PostgreSQL, ML, Excel & GeoPandas pipeline")
    p_run.add_argument("--las-dir", type=Path, default=None, help="Directory containing .LAS files")
    p_run.add_argument("--picks-file", type=Path, default=None, help="AGS/Open Alberta stratigraphic picks file")
    p_run.add_argument("--core-file", type=Path, default=None, help="Core lithology labels CSV/TSV")
    p_run.add_argument("--output-dir", type=Path, default=None, help="Output directory")
    p_run.add_argument("--database-url", type=str, default=None, help="PostgreSQL SQLAlchemy URL")
    p_run.add_argument("--n-wells", type=int, default=24, help="Sample well count if LAS dir is empty")

    sub.add_parser("data-sources", help="Show official AGS SPE 006 and Open Alberta download links")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    base_cfg = PipelineConfig()

    if args.command == "data-sources":
        _print_data_sources()
        return 0

    if args.command == "generate-sample":
        res = generate_athabasca_dataset(
            las_dir=base_cfg.las_dir,
            picks_file=base_cfg.picks_file,
            core_lithology_file=base_cfg.core_lithology_file,
            n_wells=args.n_wells,
            seed=args.seed,
        )
        print(
            f"Generated {res['well_count']} .LAS files ({res['cored_well_count']} cored wells) "
            f"in {base_cfg.las_dir}"
        )
        return 0

    if args.command == "run-all":
        cfg = PipelineConfig(
            las_dir=args.las_dir or base_cfg.las_dir,
            picks_file=args.picks_file or base_cfg.picks_file,
            core_lithology_file=args.core_file or base_cfg.core_lithology_file,
            output_dir=args.output_dir or base_cfg.output_dir,
            database_url=args.database_url or base_cfg.database_url,
        )
        run_full_pipeline(cfg, generate_if_missing=True, n_wells=args.n_wells)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
