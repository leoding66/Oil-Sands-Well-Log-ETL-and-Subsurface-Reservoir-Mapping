"""Export multi-sheet formatted Excel (.xlsx) QA exception & net-pay report."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

_HEADER_FILL = PatternFill("solid", fgColor="1B365D")
_HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="1B365D")
_SUBHEADER_FILL = PatternFill("solid", fgColor="D9E2EC")
_SUBHEADER_FONT = Font(name="Calibri", size=11, bold=True, color="102A43")
_ZEBRA_FILL = PatternFill("solid", fgColor="F7F9FC")

_STATUS_FILLS = {
    "PASS": PatternFill("solid", fgColor="D4EDDA"),
    "WARN": PatternFill("solid", fgColor="FFF3CD"),
    "FAIL": PatternFill("solid", fgColor="F8D7DA"),
    "INFO": PatternFill("solid", fgColor="E2E8F0"),
}
_STATUS_FONTS = {
    "PASS": Font(name="Calibri", size=10, bold=True, color="155724"),
    "WARN": Font(name="Calibri", size=10, bold=True, color="856404"),
    "FAIL": Font(name="Calibri", size=10, bold=True, color="721C24"),
    "INFO": Font(name="Calibri", size=10, bold=False, color="334E68"),
}
_THIN_BORDER = Border(
    left=Side(style="thin", color="CBD5E1"),
    right=Side(style="thin", color="CBD5E1"),
    top=Side(style="thin", color="CBD5E1"),
    bottom=Side(style="thin", color="CBD5E1"),
)


def _style_table_sheet(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    df: pd.DataFrame,
    status_cols: tuple[str, ...] = ("qa_status", "severity"),
    start_row: int = 1,
) -> None:
    """Write a DataFrame to an openpyxl worksheet with clean headers, borders, and auto-width."""
    columns = list(df.columns)
    for col_idx, col_name in enumerate(columns, start=1):
        cell = ws.cell(row=start_row, column=col_idx, value=col_name.replace("_", " ").title())
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = _THIN_BORDER
    ws.row_dimensions[start_row].height = 24

    for r_offset, row_vals in enumerate(df.itertuples(index=False), start=1):
        excel_row = start_row + r_offset
        for col_idx, val in enumerate(row_vals, start=1):
            col_key = columns[col_idx - 1]
            # Strip timezone from pandas Timestamps for openpyxl compatibility
            if hasattr(val, "tzinfo") and getattr(val, "tzinfo", None) is not None:
                val = val.tz_localize(None)
            elif pd.isna(val):
                val = None
            cell = ws.cell(row=excel_row, column=col_idx, value=val)
            cell.border = _THIN_BORDER
            cell.font = Font(name="Calibri", size=10)

            if col_key in status_cols and str(val) in _STATUS_FILLS:
                cell.fill = _STATUS_FILLS[str(val)]
                cell.font = _STATUS_FONTS[str(val)]
                cell.alignment = Alignment(horizontal="center", vertical="center")
            elif r_offset % 2 == 0:
                cell.fill = _ZEBRA_FILL

            if isinstance(val, float):
                if "pct" in col_key:
                    cell.number_format = "0.00"
                elif col_key in ("net_to_gross", "avg_porosity", "avg_vshale", "avg_sw"):
                    cell.number_format = "0.000"
                else:
                    cell.number_format = "0.00"

    # Freeze header row and apply auto-filter
    ws.freeze_panes = f"A{start_row + 1}"
    last_col_letter = get_column_letter(max(len(columns), 1))
    last_row = start_row + len(df)
    ws.auto_filter.ref = f"A{start_row}:{last_col_letter}{last_row}"

    # Auto-fit column widths
    for col_idx, col_name in enumerate(columns, start=1):
        max_len = len(col_name.replace("_", " ")) + 4
        for r in range(start_row + 1, min(last_row + 1, start_row + 250)):
            val = ws.cell(row=r, column=col_idx).value
            if val is not None:
                max_len = max(max_len, min(len(str(val)) + 3, 48))
        ws.column_dimensions[get_column_letter(col_idx)].width = max(max_len, 12)


def export_qa_excel_report(
    output_path: Path,
    qa_summary_df: pd.DataFrame,
    qa_flags_df: pd.DataFrame,
    curve_completeness_df: pd.DataFrame,
    net_pay_df: pd.DataFrame,
    cv_metrics: dict[str, Any] | None = None,
) -> Path:
    """Generate a multi-sheet .xlsx QA Exception & Subsurface Summary Report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()

    # -------------------------------------------------------------------------
    # Sheet 1: Executive Summary
    # -------------------------------------------------------------------------
    ws_exec = wb.active
    ws_exec.title = "Executive Summary"
    ws_exec["A1"] = "Alberta Oil Sands Well Log QA & Subsurface Lithology Report"
    ws_exec["A1"].font = _TITLE_FONT
    ws_exec["A2"] = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Source: PostgreSQL Normalized Schema"
    ws_exec["A2"].font = Font(name="Calibri", size=10, italic=True, color="486581")

    total_wells = len(qa_summary_df)
    pass_cnt = int((qa_summary_df["qa_status"] == "PASS").sum())
    warn_cnt = int((qa_summary_df["qa_status"] == "WARN").sum())
    fail_cnt = int((qa_summary_df["qa_status"] == "FAIL").sum())
    avg_comp = round(float(qa_summary_df["completeness_pct"].mean()), 2) if total_wells else 0.0
    failed_flags = qa_flags_df[~qa_flags_df["passed"].astype(bool)] if not qa_flags_df.empty else pd.DataFrame()
    avg_net_pay = round(float(net_pay_df["net_pay_m"].mean()), 2) if not net_pay_df.empty else 0.0
    max_net_pay = round(float(net_pay_df["net_pay_m"].max()), 2) if not net_pay_df.empty else 0.0

    kpis = [
        ("Total Wells Analyzed", total_wells),
        ("QA PASS Wells", pass_cnt),
        ("QA WARN Wells", warn_cnt),
        ("QA FAIL Wells", fail_cnt),
        ("Mean Key-Curve Completeness (%)", avg_comp),
        ("Total Failed QA Checks", len(failed_flags)),
        ("Mean McMurray-Wabiskaw Net Pay (m)", avg_net_pay),
        ("Max Well Net Pay (m)", max_net_pay),
    ]
    if cv_metrics:
        kpis.extend(
            [
                ("ML Validation Strategy", cv_metrics.get("cv_strategy", "GroupKFold")),
                ("Held-Out Well Accuracy", cv_metrics.get("overall_accuracy", 0.0)),
                ("Held-Out Well Macro F1", cv_metrics.get("overall_macro_f1", 0.0)),
                ("Held-Out Well Weighted F1", cv_metrics.get("overall_weighted_f1", 0.0)),
            ]
        )

    ws_exec["A4"] = "Metric"
    ws_exec["B4"] = "Value"
    for col in ("A4", "B4"):
        ws_exec[col].fill = _HEADER_FILL
        ws_exec[col].font = _HEADER_FONT
        ws_exec[col].border = _THIN_BORDER

    for idx, (label, value) in enumerate(kpis, start=5):
        c1 = ws_exec.cell(row=idx, column=1, value=label)
        c2 = ws_exec.cell(row=idx, column=2, value=value)
        c1.border = _THIN_BORDER
        c2.border = _THIN_BORDER
        c1.font = Font(name="Calibri", size=10, bold=True)
        c2.font = Font(name="Calibri", size=10)
        if "PASS" in label:
            c2.fill = _STATUS_FILLS["PASS"]
        elif "WARN" in label:
            c2.fill = _STATUS_FILLS["WARN"]
        elif "FAIL" in label and "Failed" not in label:
            c2.fill = _STATUS_FILLS["FAIL"]

    # Breakdown of failed checks by check_name
    breakdown_start = 5 + len(kpis) + 2
    ws_exec.cell(row=breakdown_start, column=1, value="QA Exception Breakdown by Check Type").font = _SUBHEADER_FONT
    if not failed_flags.empty:
        breakdown = (
            failed_flags.groupby(["check_name", "severity"], as_index=False)
            .agg(failed_count=("uwi", "count"), affected_wells=("uwi", "nunique"))
            .sort_values("failed_count", ascending=False)
        )
        _style_table_sheet(ws_exec, breakdown, status_cols=("severity",), start_row=breakdown_start + 1)

    ws_exec.column_dimensions["A"].width = 38
    ws_exec.column_dimensions["B"].width = 34
    ws_exec.column_dimensions["C"].width = 18
    ws_exec.column_dimensions["D"].width = 18

    # -------------------------------------------------------------------------
    # Sheet 2: Flagged Wells (WARN + FAIL exceptions)
    # -------------------------------------------------------------------------
    ws_flagged = wb.create_sheet("Flagged Wells")
    flagged_wells_df = qa_summary_df[qa_summary_df["qa_status"] != "PASS"].copy()
    if flagged_wells_df.empty:
        flagged_wells_df = pd.DataFrame([{"message": "All wells passed QA checks."}])
    _style_table_sheet(ws_flagged, flagged_wells_df, status_cols=("qa_status",))

    # -------------------------------------------------------------------------
    # Sheet 3: All Wells QA Summary
    # -------------------------------------------------------------------------
    ws_all = wb.create_sheet("All Wells QA Summary")
    _style_table_sheet(ws_all, qa_summary_df, status_cols=("qa_status",))

    # -------------------------------------------------------------------------
    # Sheet 4: QA Check Details (Failed Checks First)
    # -------------------------------------------------------------------------
    ws_flags = wb.create_sheet("QA Check Details")
    _style_table_sheet(ws_flags, qa_flags_df, status_cols=("qa_status", "severity"))

    # -------------------------------------------------------------------------
    # Sheet 5: Curve Missing Depth Matrix (%)
    # -------------------------------------------------------------------------
    ws_matrix = wb.create_sheet("Missing Depth Matrix")
    if not curve_completeness_df.empty:
        pivot = (
            curve_completeness_df.pivot_table(
                index=["uwi", "well_name", "qa_status"],
                columns="standard_mnemonic",
                values="missing_pct",
                aggfunc="first",
            )
            .reset_index()
        )
        pivot.columns = [str(c) for c in pivot.columns]
        _style_table_sheet(ws_matrix, pivot, status_cols=("qa_status",))

    # -------------------------------------------------------------------------
    # Sheet 6: Net Pay & Lithology Summary
    # -------------------------------------------------------------------------
    ws_pay = wb.create_sheet("Net Pay Summary")
    _style_table_sheet(ws_pay, net_pay_df, status_cols=("qa_status",))

    wb.save(output_path)
    return output_path
