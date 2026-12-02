"""PostgreSQL database manager using SQLAlchemy 2.0 + psycopg (PostgreSQL v3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from oilsands_qa.config import PipelineConfig
from oilsands_qa.qa.parser import ParsedWell
from oilsands_qa.qa.quality import WellQAResult


class PostgresRepository:
    """Normalized PostgreSQL repository for Alberta Oil Sands well log QA & lithology."""

    def __init__(self, database_url: str | None = None, schema_path: Path | None = None) -> None:
        cfg = PipelineConfig()
        self.database_url = database_url or cfg.database_url
        self.schema_path = schema_path or cfg.schema_sql_path
        if not self.database_url.startswith("postgresql"):
            raise ValueError(
                f"PostgreSQL connection URL required (got '{self.database_url}'). "
                "Expected 'postgresql+psycopg://user:password@host:port/dbname'."
            )
        self.engine: Engine = create_engine(self.database_url, pool_pre_ping=True, future=True)

    def test_connection(self) -> str:
        """Verify PostgreSQL connectivity and return server version string."""
        with self.engine.connect() as conn:
            return str(conn.execute(text("SELECT version()")).scalar_one())

    def initialize_schema(self) -> None:
        """Execute sql/schema.sql against PostgreSQL to create tables, indexes, and views."""
        sql_script = self.schema_path.read_text(encoding="utf-8")
        raw_conn = self.engine.raw_connection()
        try:
            with raw_conn.cursor() as cur:
                cur.execute(sql_script)
            raw_conn.commit()
        finally:
            raw_conn.close()

    def upsert_wells_and_qa(
        self,
        parsed_wells: list[ParsedWell],
        qa_results: list[WellQAResult],
    ) -> dict[str, int]:
        """Upsert well headers, curve metadata, and QA flags into PostgreSQL.

        Returns mapping of UWI -> well_id.
        """
        qa_by_uwi = {r.uwi: r for r in qa_results}
        uwi_to_id: dict[str, int] = {}

        upsert_well_sql = text(
            """
            INSERT INTO wells (
                uwi, well_name, operator, field, province, country,
                latitude, longitude, kb_elev_m,
                start_depth_m, stop_depth_m, step_m, depth_unit,
                log_date, source_file, qa_status, completeness_pct,
                flagged_checks_cnt, updated_at
            ) VALUES (
                :uwi, :well_name, :operator, :field, :province, :country,
                :latitude, :longitude, :kb_elev_m,
                :start_depth_m, :stop_depth_m, :step_m, :depth_unit,
                :log_date, :source_file, :qa_status, :completeness_pct,
                :flagged_checks_cnt, NOW()
            )
            ON CONFLICT (uwi) DO UPDATE SET
                well_name = EXCLUDED.well_name,
                operator = EXCLUDED.operator,
                field = EXCLUDED.field,
                latitude = EXCLUDED.latitude,
                longitude = EXCLUDED.longitude,
                kb_elev_m = EXCLUDED.kb_elev_m,
                start_depth_m = EXCLUDED.start_depth_m,
                stop_depth_m = EXCLUDED.stop_depth_m,
                step_m = EXCLUDED.step_m,
                depth_unit = EXCLUDED.depth_unit,
                log_date = EXCLUDED.log_date,
                source_file = EXCLUDED.source_file,
                qa_status = EXCLUDED.qa_status,
                completeness_pct = EXCLUDED.completeness_pct,
                flagged_checks_cnt = EXCLUDED.flagged_checks_cnt,
                updated_at = NOW()
            RETURNING well_id
            """
        )

        upsert_curve_sql = text(
            """
            INSERT INTO well_curves (
                well_id, mnemonic, standard_mnemonic, unit, expected_unit,
                unit_mismatch, sample_count, missing_count, missing_pct,
                min_val, max_val, mean_val, std_val
            ) VALUES (
                :well_id, :mnemonic, :standard_mnemonic, :unit, :expected_unit,
                :unit_mismatch, :sample_count, :missing_count, :missing_pct,
                :min_val, :max_val, :mean_val, :std_val
            )
            ON CONFLICT (well_id, mnemonic) DO UPDATE SET
                standard_mnemonic = EXCLUDED.standard_mnemonic,
                unit = EXCLUDED.unit,
                expected_unit = EXCLUDED.expected_unit,
                unit_mismatch = EXCLUDED.unit_mismatch,
                sample_count = EXCLUDED.sample_count,
                missing_count = EXCLUDED.missing_count,
                missing_pct = EXCLUDED.missing_pct,
                min_val = EXCLUDED.min_val,
                max_val = EXCLUDED.max_val,
                mean_val = EXCLUDED.mean_val,
                std_val = EXCLUDED.std_val
            """
        )

        insert_flag_sql = text(
            """
            INSERT INTO qa_flags (
                well_id, curve_mnemonic, check_name, severity,
                passed, metric_value, details
            ) VALUES (
                :well_id, :curve_mnemonic, :check_name, :severity,
                :passed, :metric_value, :details
            )
            """
        )

        with self.engine.begin() as conn:
            for pw in parsed_wells:
                hdr = dict(pw.header)
                qa = qa_by_uwi[hdr["uwi"]]
                hdr["qa_status"] = qa.qa_status
                hdr["completeness_pct"] = qa.completeness_pct
                hdr["flagged_checks_cnt"] = qa.flagged_checks_cnt

                well_id = int(conn.execute(upsert_well_sql, hdr).scalar_one())
                uwi_to_id[hdr["uwi"]] = well_id

                # Upsert curve stats
                for stat in qa.curve_stats:
                    row = {k: v for k, v in stat.items() if k != "uwi"}
                    row["well_id"] = well_id
                    conn.execute(upsert_curve_sql, row)

                # Replace prior QA flags for this well so reruns stay clean
                conn.execute(text("DELETE FROM qa_flags WHERE well_id = :wid"), {"wid": well_id})
                if qa.qa_flags:
                    flag_rows = [
                        {
                            "well_id": well_id,
                            "curve_mnemonic": f["curve_mnemonic"],
                            "check_name": f["check_name"],
                            "severity": f["severity"],
                            "passed": bool(f["passed"]),
                            "metric_value": f["metric_value"],
                            "details": f["details"],
                        }
                        for f in qa.qa_flags
                    ]
                    conn.execute(insert_flag_sql, flag_rows)

        return uwi_to_id

    def upsert_stratigraphic_picks(
        self, picks_df: pd.DataFrame, uwi_to_id: dict[str, int]
    ) -> int:
        """Upsert AGS SPE 006 / Open Alberta stratigraphic picks into PostgreSQL."""
        if picks_df.empty:
            return 0

        sql = text(
            """
            INSERT INTO stratigraphic_picks (
                well_id, formation_name, top_depth_m, base_depth_m, source
            ) VALUES (
                :well_id, :formation_name, :top_depth_m, :base_depth_m, :source
            )
            ON CONFLICT (well_id, formation_name) DO UPDATE SET
                top_depth_m = EXCLUDED.top_depth_m,
                base_depth_m = EXCLUDED.base_depth_m,
                source = EXCLUDED.source
            """
        )
        rows: list[dict[str, Any]] = []
        for rec in picks_df.to_dict(orient="records"):
            wid = uwi_to_id.get(str(rec["uwi"]))
            if wid is None:
                continue
            base_val = rec.get("base_depth_m")
            rows.append(
                {
                    "well_id": wid,
                    "formation_name": str(rec["formation_name"]),
                    "top_depth_m": float(rec["top_depth_m"]),
                    "base_depth_m": None if pd.isna(base_val) else float(base_val),
                    "source": str(rec.get("source", "AGS_SPE006")),
                }
            )
        if not rows:
            return 0
        with self.engine.begin() as conn:
            conn.execute(sql, rows)
        return len(rows)

    def upsert_lithology_predictions(
        self,
        predictions_df: pd.DataFrame,
        uwi_to_id: dict[str, int],
        model_version: str = "rf_groupkfold_v1",
    ) -> int:
        """Store depth-by-depth cleaned curves, petrophysics, and ML lithology predictions."""
        if predictions_df.empty:
            return 0

        sql_pg = """
            INSERT INTO lithology_predictions (
                well_id, depth_m, gr_gapi, res_ohmm, rhob_gcc, nphi_vv,
                vsh, phie, sw, true_lithology, predicted_lithology,
                pred_confidence, is_net_pay, model_version
            ) VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s
            )
            ON CONFLICT (well_id, depth_m) DO UPDATE SET
                gr_gapi = EXCLUDED.gr_gapi,
                res_ohmm = EXCLUDED.res_ohmm,
                rhob_gcc = EXCLUDED.rhob_gcc,
                nphi_vv = EXCLUDED.nphi_vv,
                vsh = EXCLUDED.vsh,
                phie = EXCLUDED.phie,
                sw = EXCLUDED.sw,
                true_lithology = EXCLUDED.true_lithology,
                predicted_lithology = EXCLUDED.predicted_lithology,
                pred_confidence = EXCLUDED.pred_confidence,
                is_net_pay = EXCLUDED.is_net_pay,
                model_version = EXCLUDED.model_version
        """

        def _f(val: Any) -> float | None:
            return None if pd.isna(val) else float(val)

        rows: list[tuple[Any, ...]] = []
        for rec in predictions_df.to_dict(orient="records"):
            wid = uwi_to_id.get(str(rec["UWI"]))
            if wid is None:
                continue
            true_lith = rec.get("true_lithology")
            rows.append(
                (
                    wid,
                    float(rec["DEPT"]),
                    _f(rec.get("GR")),
                    _f(rec.get("RESD")),
                    _f(rec.get("RHOB")),
                    _f(rec.get("NPHI")),
                    _f(rec.get("VSH")),
                    _f(rec.get("PHIE")),
                    _f(rec.get("SW")),
                    None if pd.isna(true_lith) else str(true_lith),
                    str(rec["predicted_lithology"]),
                    _f(rec.get("pred_confidence")),
                    bool(rec.get("is_net_pay", False)),
                    model_version,
                )
            )

        if not rows:
            return 0
        raw_conn = self.engine.raw_connection()
        try:
            with raw_conn.cursor() as cur:
                cur.executemany(sql_pg, rows)
            raw_conn.commit()
        finally:
            raw_conn.close()
        return len(rows)

    def upsert_net_pay_summary(
        self, net_pay_df: pd.DataFrame, uwi_to_id: dict[str, int]
    ) -> int:
        """Store per-well McMurray/Wabiskaw net-pay summary metrics in PostgreSQL."""
        if net_pay_df.empty:
            return 0

        sql = text(
            """
            INSERT INTO net_pay_summary (
                well_id, formation_name, gross_thickness_m, net_sand_m,
                net_pay_m, net_to_gross, avg_porosity, avg_vshale,
                avg_sw, dominant_lithology
            ) VALUES (
                :well_id, :formation_name, :gross_thickness_m, :net_sand_m,
                :net_pay_m, :net_to_gross, :avg_porosity, :avg_vshale,
                :avg_sw, :dominant_lithology
            )
            ON CONFLICT (well_id, formation_name) DO UPDATE SET
                gross_thickness_m = EXCLUDED.gross_thickness_m,
                net_sand_m = EXCLUDED.net_sand_m,
                net_pay_m = EXCLUDED.net_pay_m,
                net_to_gross = EXCLUDED.net_to_gross,
                avg_porosity = EXCLUDED.avg_porosity,
                avg_vshale = EXCLUDED.avg_vshale,
                avg_sw = EXCLUDED.avg_sw,
                dominant_lithology = EXCLUDED.dominant_lithology
            """
        )

        def _f(val: Any) -> float | None:
            return None if pd.isna(val) else float(val)

        rows: list[dict[str, Any]] = []
        for rec in net_pay_df.to_dict(orient="records"):
            wid = uwi_to_id.get(str(rec["uwi"]))
            if wid is None:
                continue
            rows.append(
                {
                    "well_id": wid,
                    "formation_name": str(rec.get("formation_name", "McMurray-Wabiskaw")),
                    "gross_thickness_m": float(rec["gross_thickness_m"]),
                    "net_sand_m": float(rec["net_sand_m"]),
                    "net_pay_m": float(rec["net_pay_m"]),
                    "net_to_gross": float(rec["net_to_gross"]),
                    "avg_porosity": _f(rec.get("avg_porosity")),
                    "avg_vshale": _f(rec.get("avg_vshale")),
                    "avg_sw": _f(rec.get("avg_sw")),
                    "dominant_lithology": str(rec.get("dominant_lithology", "Unknown")),
                }
            )
        if not rows:
            return 0
        with self.engine.begin() as conn:
            conn.execute(sql, rows)
        return len(rows)

    # -------------------------------------------------------------------------
    # Analytical Read Queries (back Excel reporting & GeoPandas mapping)
    # -------------------------------------------------------------------------

    def fetch_qa_exception_summary(self) -> pd.DataFrame:
        return pd.read_sql(
            "SELECT * FROM vw_qa_exception_summary ORDER BY qa_status ASC, missing_depth_pct DESC, uwi ASC",
            self.engine,
        )

    def fetch_qa_flags(self) -> pd.DataFrame:
        query = """
            SELECT
                w.uwi, w.well_name, w.qa_status,
                f.curve_mnemonic, f.check_name, f.severity,
                f.passed, f.metric_value, f.details, f.checked_at
            FROM qa_flags f
            JOIN wells w ON w.well_id = f.well_id
            ORDER BY f.passed ASC, f.severity ASC, w.uwi ASC, f.curve_mnemonic ASC
        """
        return pd.read_sql(query, self.engine)

    def fetch_curve_completeness(self) -> pd.DataFrame:
        query = """
            SELECT
                w.uwi, w.well_name, w.qa_status,
                c.mnemonic, c.standard_mnemonic, c.unit, c.expected_unit,
                c.unit_mismatch, c.sample_count, c.missing_count, c.missing_pct,
                c.min_val, c.max_val, c.mean_val
            FROM well_curves c
            JOIN wells w ON w.well_id = c.well_id
            ORDER BY w.uwi ASC, c.standard_mnemonic ASC
        """
        return pd.read_sql(query, self.engine)

    def fetch_well_net_pay_geo(self) -> pd.DataFrame:
        return pd.read_sql(
            "SELECT * FROM vw_well_net_pay_geo ORDER BY net_pay_m DESC, uwi ASC",
            self.engine,
        )

    def fetch_lithology_predictions(self, uwi: str | None = None) -> pd.DataFrame:
        if uwi:
            query = text(
                """
                SELECT w.uwi, w.well_name, w.latitude, w.longitude, w.kb_elev_m,
                       p.depth_m, p.gr_gapi, p.res_ohmm, p.rhob_gcc, p.nphi_vv,
                       p.vsh, p.phie, p.sw, p.true_lithology, p.predicted_lithology,
                       p.pred_confidence, p.is_net_pay
                FROM lithology_predictions p
                JOIN wells w ON w.well_id = p.well_id
                WHERE w.uwi = :uwi
                ORDER BY p.depth_m ASC
                """
            )
            return pd.read_sql(query, self.engine, params={"uwi": uwi})
        query = """
            SELECT w.uwi, w.well_name, w.latitude, w.longitude, w.kb_elev_m,
                   p.depth_m, p.gr_gapi, p.res_ohmm, p.rhob_gcc, p.nphi_vv,
                   p.vsh, p.phie, p.sw, p.true_lithology, p.predicted_lithology,
                   p.pred_confidence, p.is_net_pay
            FROM lithology_predictions p
            JOIN wells w ON w.well_id = p.well_id
            ORDER BY w.uwi ASC, p.depth_m ASC
        """
        return pd.read_sql(query, self.engine)

    def fetch_stratigraphic_picks(self) -> pd.DataFrame:
        query = """
            SELECT w.uwi, w.well_name, w.kb_elev_m,
                   s.formation_name, s.top_depth_m, s.base_depth_m, s.source
            FROM stratigraphic_picks s
            JOIN wells w ON w.well_id = s.well_id
            ORDER BY w.uwi ASC, s.top_depth_m ASC
        """
        return pd.read_sql(query, self.engine)

    def dispose(self) -> None:
        self.engine.dispose()
