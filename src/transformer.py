"""Transform DHIS2 long/wide data and map facilities & regions to IMNID terms."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import normalize_region_name
from .smart_mapper import clean_whitespace

_COLUMN_ALIASES = {
    "period": ["period", "pe", "reporting period", "data period"],
    "value": ["value", "val", "data value", "data_value"],
    "org_unit": [
        "organisation unit",
        "organization unit",
        "org unit",
        "orgunit",
        "ou",
        "organisation unit id",
        "organization unit id",
        "org unit id",
        "orgunit id",
    ],
    "org_unit_name": [
        "organisation unit name",
        "organization unit name",
        "org unit name",
        "orgunit name",
        "ou name",
        "moh facility name",
        "imnid facility",
        "facility",
        "facility name",
    ],
    "org_unit_level": [
        "org unit level",
        "organisation unit level",
        "organization unit level",
        "orgunit level",
        "ou level",
        "level",
    ],
    "data": ["data", "dx", "data element", "dataelement"],
}

PERIOD_COL_RE = re.compile(r"^\d{6}$")


def _norm_header(col: object) -> str:
    return re.sub(r"\s+", " ", str(col)).strip().lower()


def _build_colmap(columns: Sequence[object]) -> Dict[str, object]:
    normalized = {_norm_header(c): c for c in columns}
    mapping: Dict[str, object] = {}
    for canonical, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in normalized:
                mapping[canonical] = normalized[alias]
                break
    return mapping


def detect_period_columns(columns: Sequence[object]) -> List[str]:
    """Return sorted list of YYYYMM period column names (preserving string form)."""
    found = []
    for col in columns:
        s = str(col).strip()
        # Handle float-like Excel headers e.g. '201707.0'
        if s.endswith(".0") and PERIOD_COL_RE.match(s[:-2]):
            s = s[:-2]
        if PERIOD_COL_RE.match(s):
            found.append(s)
    return sorted(set(found), key=int)


def load_analytics_file(path: Path) -> Tuple[pd.DataFrame, str]:
    """Load either a long-format DHIS2 analytics Excel/CSV or wide-format pivoted file.

    Returns (df, format_type) where format_type is 'long' or 'wide'.
    """
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        periods = detect_period_columns(df.columns)
        return df, ("wide" if periods else "long")

    xls = pd.ExcelFile(path)

    # First check for a long-format analytics sheet (has Period + Value)
    long_candidates = []
    wide_candidates = []
    for sheet in xls.sheet_names:
        sample = pd.read_excel(xls, sheet, nrows=5)
        colmap = _build_colmap(sample.columns)
        periods = detect_period_columns(sample.columns)
        if "period" in colmap and "value" in colmap and len(sample.columns) >= 3:
            # Exclude 2-column "Summary by Period" sheets
            if "org_unit" in colmap or "org_unit_name" in colmap:
                long_candidates.append((len(colmap), sheet))
        if len(periods) >= 2:
            wide_candidates.append((len(periods), sheet))

    if long_candidates:
        long_candidates.sort(reverse=True)
        sheet = long_candidates[0][1]
        print(f"[load] Using long-format sheet '{sheet}' from {path.name}")
        return pd.read_excel(xls, sheet), "long"

    if wide_candidates:
        wide_candidates.sort(reverse=True)
        sheet = wide_candidates[0][1]
        print(f"[load] Using wide-format sheet '{sheet}' from {path.name}")
        return pd.read_excel(xls, sheet), "wide"

    raise ValueError(
        f"Could not find a DHIS2 analytics or pivoted period sheet in {path}. "
        f"Sheets available: {xls.sheet_names}"
    )


def pivot_long_to_wide(
    df_long: pd.DataFrame,
    expected_periods: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Pivot long DHIS2 analytics (Period, Value, OrgUnit) into wide monthly table.

    Crucially preserves reported 0 values as 0.0 and missing periods as NaN (empty).
    """
    df = df_long.copy()
    colmap = _build_colmap(df.columns)

    rename_map = {}
    if "period" in colmap:
        rename_map[colmap["period"]] = "Period"
    if "value" in colmap:
        rename_map[colmap["value"]] = "Value"
    if "org_unit" in colmap:
        rename_map[colmap["org_unit"]] = "OrgUnit ID"
    if "org_unit_name" in colmap:
        rename_map[colmap["org_unit_name"]] = "MOH Facility Name"
    if "org_unit_level" in colmap:
        rename_map[colmap["org_unit_level"]] = "OrgUnit Level"
    df = df.rename(columns=rename_map)

    if "Period" not in df.columns or "Value" not in df.columns:
        raise ValueError(
            f"Long-format analytics requires Period and Value columns. Found: {df.columns.tolist()}"
        )

    if "OrgUnit ID" not in df.columns:
        df["OrgUnit ID"] = ""
    if "MOH Facility Name" not in df.columns:
        df["MOH Facility Name"] = df["OrgUnit ID"]
    if "OrgUnit Level" not in df.columns:
        df["OrgUnit Level"] = np.nan

    df["OrgUnit ID"] = df["OrgUnit ID"].apply(clean_whitespace)
    df["MOH Facility Name"] = df["MOH Facility Name"].apply(clean_whitespace)
    df["Period"] = (
        df["Period"]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
    )
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")

    # Pivot while keeping NaN for missing periods (NEVER fillna(0) here!)
    # IMPORTANT: dropna=True prevents pandas from generating a Cartesian product
    # across (OrgUnit ID x MOH Facility Name x OrgUnit Level).
    df["OrgUnit Level"] = df["OrgUnit Level"].fillna(-1)
    pivot = df.pivot_table(
        index=["OrgUnit ID", "MOH Facility Name", "OrgUnit Level"],
        columns="Period",
        values="Value",
        aggfunc="first",
        dropna=True,
    ).reset_index()
    pivot.loc[pivot["OrgUnit Level"] == -1, "OrgUnit Level"] = np.nan

    # Keep only rows that have at least one period or valid facility identity
    pivot = pivot[
        (pivot["OrgUnit ID"] != "") | (pivot["MOH Facility Name"] != "")
    ].copy()

    # Clean period column names
    rename_periods = {}
    for c in pivot.columns:
        s = str(c).strip()
        if s.endswith(".0") and PERIOD_COL_RE.match(s[:-2]):
            rename_periods[c] = s[:-2]
        elif PERIOD_COL_RE.match(s):
            rename_periods[c] = s
    pivot = pivot.rename(columns=rename_periods)

    present_periods = detect_period_columns(pivot.columns)
    if expected_periods:
        # Ensure all requested periods up to the latest period with actual data exist
        all_periods = sorted(
            set(present_periods) | {str(p).strip() for p in expected_periods},
            key=int,
        )
        # Trim trailing completely-empty future periods beyond the latest period with data
        if present_periods:
            max_present = max(int(p) for p in present_periods)
            all_periods = [p for p in all_periods if int(p) <= max_present]
        for p in all_periods:
            if p not in pivot.columns:
                pivot[p] = np.nan
        period_cols = all_periods
    else:
        period_cols = present_periods

    base_cols = ["OrgUnit ID", "MOH Facility Name", "OrgUnit Level"]
    pivot = pivot[base_cols + period_cols].copy()
    return pivot, period_cols


def standardize_wide_df(df_wide: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Standardize an already-wide pivoted DataFrame to standard columns + YYYYMM strings."""
    df = df_wide.copy()

    # Normalize period headers to clean YYYYMM strings
    rename_map = {}
    for col in df.columns:
        s = str(col).strip()
        if s.endswith(".0") and PERIOD_COL_RE.match(s[:-2]):
            rename_map[col] = s[:-2]
        elif PERIOD_COL_RE.match(s):
            rename_map[col] = s
    df = df.rename(columns=rename_map)

    colmap = _build_colmap(df.columns)
    meta_rename = {}
    if "org_unit" in colmap and colmap["org_unit"] != "OrgUnit ID":
        meta_rename[colmap["org_unit"]] = "OrgUnit ID"
    if "org_unit_name" in colmap and colmap["org_unit_name"] != "MOH Facility Name":
        meta_rename[colmap["org_unit_name"]] = "MOH Facility Name"
    if "org_unit_level" in colmap and colmap["org_unit_level"] != "OrgUnit Level":
        meta_rename[colmap["org_unit_level"]] = "OrgUnit Level"
    df = df.rename(columns=meta_rename)

    if "OrgUnit ID" not in df.columns:
        df["OrgUnit ID"] = ""
    if "MOH Facility Name" not in df.columns:
        df["MOH Facility Name"] = ""
    if "OrgUnit Level" not in df.columns:
        df["OrgUnit Level"] = np.nan

    df["OrgUnit ID"] = df["OrgUnit ID"].apply(clean_whitespace)
    df["MOH Facility Name"] = df["MOH Facility Name"].apply(clean_whitespace)

    period_cols = detect_period_columns(df.columns)
    for p in period_cols:
        df[p] = pd.to_numeric(df[p], errors="coerce")

    return df[["OrgUnit ID", "MOH Facility Name", "OrgUnit Level"] + period_cols], period_cols


def map_facilities_and_regions(
    df_wide: pd.DataFrame,
    period_cols: Sequence[str],
    df_master: pd.DataFrame,
    include_missing_imnid_rows: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Filter wide DHIS2 data to IMNID facilities and map MOH -> IMNID names & Regions.

    Returns:
      - mapped_df: Columns = [Region, IMNID Facility, MOH Facility Name, OrgUnit ID,
                              OrgUnit Level, Match Status, <period_cols...>]
      - coverage_df: Diagnostics showing which IMNID facilities matched vs had no data.
    """
    master = df_master.copy()
    for col in ("IMNID Facility", "Region", "MOH Facility Name", "OrgUnit ID", "Match Status"):
        if col not in master.columns:
            master[col] = ""
        master[col] = master[col].apply(clean_whitespace)

    wide = df_wide.copy()
    wide["_uid_key"] = wide["OrgUnit ID"].apply(clean_whitespace)
    wide["_moh_key"] = wide["MOH Facility Name"].apply(clean_whitespace).str.lower()

    # Build lookup dicts from wide DHIS2 data
    wide_by_uid: Dict[str, pd.Series] = {}
    wide_by_moh: Dict[str, pd.Series] = {}
    for _, wrow in wide.iterrows():
        if wrow["_uid_key"]:
            wide_by_uid[wrow["_uid_key"]] = wrow
        if wrow["_moh_key"]:
            wide_by_moh[wrow["_moh_key"]] = wrow

    matched_rows: List[Dict[str, object]] = []
    coverage_rows: List[Dict[str, object]] = []

    for _, mrow in master.iterrows():
        imnid_name = mrow["IMNID Facility"]
        region = normalize_region_name(mrow["Region"]) or mrow["Region"]
        moh_name = mrow["MOH Facility Name"]
        uid = mrow["OrgUnit ID"]
        match_status = mrow["Match Status"]

        # Match priority: 1) OrgUnit ID, 2) exact MOH Facility Name (case-insensitive),
        # 3) IMNID Facility Name (in case input file was already converted to IMNID names)
        data_row = None
        link_method = ""
        if uid and uid in wide_by_uid:
            data_row = wide_by_uid[uid]
            link_method = "org_unit_id"
        elif moh_name and moh_name.lower() in wide_by_moh:
            data_row = wide_by_moh[moh_name.lower()]
            link_method = "moh_name"
        elif imnid_name and imnid_name.lower() in wide_by_moh:
            data_row = wide_by_moh[imnid_name.lower()]
            link_method = "imnid_name"

        if data_row is not None:
            out_row: Dict[str, object] = {
                "Region": region,
                "IMNID Facility": imnid_name,
                "MOH Facility Name": moh_name or data_row["MOH Facility Name"],
                "OrgUnit ID": uid or data_row["OrgUnit ID"],
                "OrgUnit Level": (
                    data_row["OrgUnit Level"]
                    if not pd.isna(data_row["OrgUnit Level"])
                    else mrow.get("OrgUnit Level", np.nan)
                ),
                "Match Status": match_status or "verified",
            }
            non_empty = 0
            zero_cnt = 0
            empty_cnt = 0
            for p in period_cols:
                val = data_row[p]
                out_row[p] = val
                if pd.isna(val):
                    empty_cnt += 1
                else:
                    non_empty += 1
                    if float(val) == 0.0:
                        zero_cnt += 1

            matched_rows.append(out_row)
            coverage_rows.append(
                {
                    "Region": region,
                    "IMNID Facility": imnid_name,
                    "MOH Facility Name": out_row["MOH Facility Name"],
                    "OrgUnit ID": out_row["OrgUnit ID"],
                    "Data Status": "matched",
                    "Link Method": link_method,
                    "Match Status": out_row["Match Status"],
                    "Reported Months": non_empty,
                    "Zero Months": zero_cnt,
                    "Empty Months": empty_cnt,
                }
            )
        else:
            status_label = (
                "no_dhis2_mapping" if not moh_name and not uid else "no_analytics_data"
            )
            coverage_rows.append(
                {
                    "Region": region,
                    "IMNID Facility": imnid_name,
                    "MOH Facility Name": moh_name,
                    "OrgUnit ID": uid,
                    "Data Status": status_label,
                    "Link Method": "",
                    "Match Status": match_status or "unmapped",
                    "Reported Months": 0,
                    "Zero Months": 0,
                    "Empty Months": len(period_cols),
                }
            )
            if include_missing_imnid_rows and (moh_name or uid):
                out_row = {
                    "Region": region,
                    "IMNID Facility": imnid_name,
                    "MOH Facility Name": moh_name,
                    "OrgUnit ID": uid,
                    "OrgUnit Level": mrow.get("OrgUnit Level", np.nan),
                    "Match Status": match_status or "verified",
                }
                for p in period_cols:
                    out_row[p] = np.nan
                matched_rows.append(out_row)

    meta_cols = [
        "Region",
        "IMNID Facility",
        "MOH Facility Name",
        "OrgUnit ID",
        "OrgUnit Level",
        "Match Status",
    ]
    mapped_df = pd.DataFrame(matched_rows, columns=meta_cols + list(period_cols))
    if not mapped_df.empty:
        mapped_df = mapped_df.sort_values(
            ["Region", "IMNID Facility"], kind="stable"
        ).reset_index(drop=True)

    coverage_df = pd.DataFrame(coverage_rows)
    if not coverage_df.empty:
        coverage_df = coverage_df.sort_values(
            ["Data Status", "Region", "IMNID Facility"], kind="stable"
        ).reset_index(drop=True)

    return mapped_df, coverage_df
