"""Run tracking and finalized Excel export in exact IMNID dashboard format.

Generates:
  - aggregated_admission_mothers.xlsx  (Sheet1: region_name, org_unit_name, <YYYYMM...>, source)
  - aggregated_admission_newborn.xlsx  (Sheet1: region_name, org_unit_name, <YYYYMM...>, source)

Previously empty cells populated with the prior-months average are highlighted in amber
(#FFF2CC fill + #9C6500 bold font + formula comment) while reported 0s stay unhighlighted.
"""

from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import pandas as pd
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .config import LATEST_DIR, RUN_HISTORY_FILE, RUNS_DIR

OUTPUT_FILENAMES = {
    "maternal": "aggregated_admission_mothers.xlsx",
    "newborn": "aggregated_admission_newborn.xlsx",
}

# Clean Excel styling
HEADER_FILL = PatternFill(start_color="0F4C5C", end_color="0F4C5C", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=10)

# Highlight for empty cells populated with prior-months average
IMPUTED_FILL = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
IMPUTED_FONT = Font(color="9C6500", bold=True, size=10)

EMR_FILL = PatternFill(start_color="E0F2FE", end_color="E0F2FE", fill_type="solid")
EMR_FONT = Font(color="0369A1", bold=True, size=10)
DHIS_FILL = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
DHIS_FONT = Font(color="475569", bold=False, size=10)

THIN_BORDER = Border(
    left=Side(style="thin", color="E2E8F0"),
    right=Side(style="thin", color="E2E8F0"),
    top=Side(style="thin", color="E2E8F0"),
    bottom=Side(style="thin", color="E2E8F0"),
)


def create_run_dir(run_tag: Optional[str] = None) -> tuple[str, Path]:
    """Create a timestamped run directory under outputs/runs/."""
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{ts}_{run_tag}" if run_tag else ts
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_id, run_dir


def build_final_dashboard_table(
    df_imputed: pd.DataFrame, period_cols: Sequence[str]
) -> pd.DataFrame:
    """Build the exact downstream schema:
    ['region_name', 'org_unit_name', 201707, 201708, ..., 'source']
    """
    out = pd.DataFrame()
    out["region_name"] = df_imputed["Region"].values if "Region" in df_imputed.columns else ""
    out["org_unit_name"] = (
        df_imputed["IMNID Facility"].values
        if "IMNID Facility" in df_imputed.columns
        else ""
    )

    for p in period_cols:
        col_key = int(p) if str(p).isdigit() else p
        out[col_key] = df_imputed[p].values

    if "source" in df_imputed.columns:
        out["source"] = df_imputed["source"].values
    else:
        out["source"] = "DHIS"

    # Sort alphabetically by org_unit_name (matches reference files)
    out = out.sort_values("org_unit_name", kind="stable").reset_index(drop=True)
    return out


def _build_imputed_lookup(
    imputation_audit: Optional[pd.DataFrame],
) -> Dict[Tuple[str, str], dict]:
    lookup: Dict[Tuple[str, str], dict] = {}
    if imputation_audit is None or imputation_audit.empty:
        return lookup
    imp = imputation_audit[imputation_audit["Status"] == "imputed"]
    for _, row in imp.iterrows():
        fac = str(row.get("IMNID Facility", "")).strip()
        per = str(row.get("Period", "")).strip()
        if per.endswith(".0"):
            per = per[:-2]
        if fac and per:
            lookup[(fac, per)] = {
                "prior_months": int(row.get("Prior Non-Empty Months", 0)),
                "prior_sum": row.get("Prior Sum"),
                "value": row.get("Imputed Value"),
            }
    return lookup


def _style_worksheet(
    ws,
    imputed_lookup: Optional[Dict[Tuple[str, str], dict]] = None,
    freeze_cell: str = "C2",
) -> None:
    if ws.max_row < 1 or ws.max_column < 1:
        return

    headers = [
        str(ws.cell(row=1, column=c).value or "").strip()
        for c in range(1, ws.max_column + 1)
    ]

    for col_idx in range(1, ws.max_column + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = THIN_BORDER
    ws.row_dimensions[1].height = 24

    fac_col_idx = None
    for name in ("org_unit_name", "IMNID Facility", "MOH Facility Name"):
        if name in headers:
            fac_col_idx = headers.index(name) + 1
            break
    source_col_idx = (headers.index("source") + 1) if "source" in headers else None

    for row_idx in range(2, ws.max_row + 1):
        fac_name = (
            str(ws.cell(row=row_idx, column=fac_col_idx).value or "").strip()
            if fac_col_idx
            else ""
        )
        for col_idx, col_name in enumerate(headers, start=1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.border = THIN_BORDER

            if imputed_lookup and fac_name and (fac_name, col_name) in imputed_lookup:
                info = imputed_lookup[(fac_name, col_name)]
                cell.fill = IMPUTED_FILL
                cell.font = IMPUTED_FONT
                cell.comment = Comment(
                    f"Empty in DHIS2 — populated with average of {info['prior_months']} prior months:\n"
                    f"{info['prior_sum']} / {info['prior_months']} = {info['value']}",
                    "IMNID Pipeline",
                )
            elif source_col_idx and col_idx == source_col_idx:
                val = str(cell.value or "").strip().upper()
                if val == "EMR":
                    cell.fill = EMR_FILL
                    cell.font = EMR_FONT
                    cell.alignment = Alignment(horizontal="center")
                elif val == "DHIS":
                    cell.fill = DHIS_FILL
                    cell.font = DHIS_FONT
                    cell.alignment = Alignment(horizontal="center")

    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        max_len = len(headers[col_idx - 1])
        for row_idx in range(2, min(ws.max_row + 1, 200)):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 10), 46)

    if freeze_cell and ws.max_row > 1:
        ws.freeze_panes = freeze_cell


def export_dataset_outputs(
    run_dir: Path,
    dataset_key: str,
    dataset_label: str,
    value_label: str,
    data_element_uid: str,
    df_raw_mapped: pd.DataFrame,
    df_imputed: pd.DataFrame,
    imputation_audit: pd.DataFrame,
    coverage_df: pd.DataFrame,
    period_cols: Sequence[str],
    run_id: str,
    extra_metadata: Optional[Dict[str, object]] = None,
) -> Dict[str, Path]:
    """Write the finalized Excel file (`aggregated_admission_mothers.xlsx` or
    `aggregated_admission_newborn.xlsx`) with exact `Sheet1` columns and amber highlights
    for imputed cells, plus a sidecar audit CSV for web UI tooltips."""
    final_df = build_final_dashboard_table(df_imputed, period_cols)
    imputed_lookup = _build_imputed_lookup(imputation_audit)

    out_filename = OUTPUT_FILENAMES.get(dataset_key, f"{dataset_key}_final.xlsx")
    excel_path = run_dir / out_filename
    audit_path = run_dir / f"{dataset_key}_imputation_audit.csv"

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        final_df.to_excel(writer, sheet_name="Sheet1", index=False)
        _style_worksheet(
            writer.book["Sheet1"],
            imputed_lookup=imputed_lookup,
            freeze_cell="C2",
        )

    imputation_audit.to_csv(audit_path, index=False)
    return {"excel": excel_path, "audit_csv": audit_path}


def sync_latest_dir(run_dir: Path) -> Path:
    """Copy the completed run's outputs into outputs/latest/ without failing on locked files."""
    LATEST_DIR.mkdir(parents=True, exist_ok=True)
    new_names = {f.name for f in run_dir.iterdir() if f.is_file()}

    # Best-effort cleanup of stale files from previous runs (skip if open in Excel)
    for item in LATEST_DIR.iterdir():
        if item.is_file() and item.name not in new_names:
            try:
                item.unlink()
            except PermissionError:
                print(f"  [warn] Skipped locked file in outputs/latest/: {item.name}")

    for src_file in run_dir.iterdir():
        if not src_file.is_file():
            continue
        dest = LATEST_DIR / src_file.name
        try:
            shutil.copy2(src_file, dest)
        except PermissionError as exc:
            print(
                f"  [warn] Could not overwrite locked file {dest.name} (close it in Excel to refresh latest): {exc}"
            )
    return LATEST_DIR


def append_run_history(record: Dict[str, object]) -> Path:
    """Append a single trackable run summary row to outputs/run_history.csv."""
    RUN_HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    df_new = pd.DataFrame([record])
    if RUN_HISTORY_FILE.exists():
        df_existing = pd.read_csv(RUN_HISTORY_FILE)
        df_all = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(RUN_HISTORY_FILE, index=False)
    return RUN_HISTORY_FILE
