"""Unified IMNID Maternal & Newborn Monthly DHIS2 Aggregate Pipeline.

Self-contained monthly pipeline providing:
  1. Single-login fast DHIS2 fetching for BOTH Maternal (lzhOxCHJMOV) & Newborn (wYCdkaukhi6)
  2. Smart Facility Mapping for all 124 IMNID facilities (and any newly added facilities)
  3. Long -> Wide period transformation + MOH <-> IMNID facility & region mapping
  4. Empty-cell imputation using the prior-months average (preserving explicit zeros)
  5. Canonical EMR / DHIS source column tagging
  6. Trackable monthly run snapshots, audit sheets, and cumulative run history

Usage examples:
  # Full monthly DHIS2 run (credentials read from .env or env vars):
  python run_pipeline.py

  # Only run Smart Facility Mapping against DHIS2 (or a local org-units Excel file) and save:
  python run_pipeline.py --smart-map-only --save-smart-matches
  python run_pipeline.py --smart-map-only --org-units-file path/to/all_organisation_units.xlsx --save-smart-matches

  # Offline mode using already-downloaded Maternal and/or Newborn Excel files:
  python run_pipeline.py --maternal-input path/to/maternal.xlsx --newborn-input path/to/newborn.xlsx
"""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

# Allow running directly as `python run_pipeline.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import (
    DATASETS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_DHIS2_PASSWORD,
    DEFAULT_DHIS2_URL,
    DEFAULT_DHIS2_USERNAME,
    DEFAULT_START_PERIOD,
    MASTER_MAPPING_FILE,
    ORG_UNITS_CACHE_FILE,
    current_ethiopian_period,
    generate_monthly_periods,
    load_master_mapping,
    save_master_mapping,
)
from src.dhis2_client import (
    DHIS2Client,
    build_org_unit_lookup,
    enrich_org_units_with_hierarchy,
)
from src.imputer import impute_empty_with_prior_average
from src.smart_mapper import resolve_facility_mappings
from src.source_tagger import (
    add_source_column_to_dataframe,
    load_emr_definitions,
    normalize_facility_name,
)
from src.tracker import (
    append_run_history,
    create_run_dir,
    export_dataset_outputs,
    sync_latest_dir,
)
from src.transformer import (
    load_analytics_file,
    map_facilities_and_regions,
    pivot_long_to_wide,
    standardize_wide_df,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified IMNID Maternal & Newborn Monthly DHIS2 Aggregate Pipeline"
    )

    # Mode selection
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["maternal", "newborn"],
        default=["maternal", "newborn"],
        help="Which datasets to process (default: both maternal and newborn).",
    )
    parser.add_argument(
        "--smart-map-only",
        action="store_true",
        help="Only resolve facility mappings (including the 23 unidentified facilities) and output audit report.",
    )
    parser.add_argument(
        "--tag-source-files",
        nargs="+",
        type=Path,
        default=None,
        help="Standalone mode: update the 'source' (EMR/DHIS) column in-place on specific Excel/CSV file(s).",
    )

    # DHIS2 connection options
    parser.add_argument("--dhis2-url", default=DEFAULT_DHIS2_URL, help="DHIS2 base URL")
    parser.add_argument("--username", default=DEFAULT_DHIS2_USERNAME, help="DHIS2 username")
    parser.add_argument("--password", default=DEFAULT_DHIS2_PASSWORD, help="DHIS2 password")
    parser.add_argument(
        "--refresh-org-units",
        action="store_true",
        help="Force fresh download of all DHIS2 organisation units instead of using local cache.",
    )
    parser.add_argument(
        "--fetch-all-org-units",
        action="store_true",
        help="Fetch analytics for ALL DHIS2 org units instead of fast targeted IMNID-only fetch.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Org units per analytics request (default: {DEFAULT_BATCH_SIZE}).",
    )

    # Periods
    parser.add_argument(
        "--start-period",
        default=DEFAULT_START_PERIOD,
        help=f"Start Ethiopian monthly period YYYYMM (default: {DEFAULT_START_PERIOD}).",
    )
    parser.add_argument(
        "--end-period",
        default=None,
        help="End Ethiopian monthly period YYYYMM (default: current Ethiopian month).",
    )

    # Offline / Local files
    parser.add_argument(
        "--org-units-file",
        type=Path,
        default=None,
        help="Optional local Excel/CSV file of DHIS2 org units (all levels) for smart mapping.",
    )
    parser.add_argument(
        "--maternal-input",
        type=Path,
        default=None,
        help="Offline mode: local Maternal Excel/CSV (raw DHIS2 analytics or already pivoted).",
    )
    parser.add_argument(
        "--newborn-input",
        type=Path,
        default=None,
        help="Offline mode: local Newborn/NICU Excel/CSV (raw DHIS2 analytics or already pivoted).",
    )

    # Mapping & Imputation controls
    parser.add_argument(
        "--mapping-file",
        type=Path,
        default=MASTER_MAPPING_FILE,
        help=f"Master facility-region-source mapping file (.json or .xlsx; default: {MASTER_MAPPING_FILE}).",
    )
    parser.add_argument(
        "--min-match-score",
        type=float,
        default=0.72,
        help="Minimum smart-mapping confidence score (0-1) to accept a match (default: 0.72).",
    )
    parser.add_argument(
        "--save-smart-matches",
        action="store_true",
        help="Persist accepted smart matches back into the master mapping Excel file.",
    )
    parser.add_argument(
        "--impute-mode",
        choices=["prior_non_empty", "all_prior_columns"],
        default="prior_non_empty",
        help=(
            "Denominator for prior-months average imputation: "
            "'prior_non_empty' (default; excludes un-imputable leading blanks, keeps all 0s) or "
            "'all_prior_columns' (strictly divides by index i)."
        ),
    )
    parser.add_argument(
        "--round-decimals",
        type=int,
        default=2,
        help="Decimal places for imputed averages (use 0 for whole integers; default: 2).",
    )
    parser.add_argument(
        "--include-empty-facilities",
        action="store_true",
        help="Include all-blank rows in the final table for mapped facilities with zero DHIS2 data.",
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help="Optional label appended to the run folder ID (e.g. 'tikimt_2019').",
    )

    return parser.parse_args()


def _load_org_units_from_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path, sheet_name=0)
    # Normalize column headers if slightly different
    rename = {}
    for col in df.columns:
        low = str(col).strip().lower()
        if low in ("id", "orgunit id", "organisation unit id", "org unit id", "ou"):
            rename[col] = "OrgUnit ID"
        elif low in ("name", "displayname", "orgunit name", "organisation unit name", "org unit name"):
            rename[col] = "OrgUnit Name"
        elif low in ("level", "org unit level", "orgunit level"):
            rename[col] = "Level"
        elif low == "path":
            rename[col] = "Path"
        elif low in ("parent name", "parent_name"):
            rename[col] = "Parent Name"
    df = df.rename(columns=rename)
    if "Path" in df.columns and "DHIS2 Region" not in df.columns and "OrgUnit ID" in df.columns:
        df = enrich_org_units_with_hierarchy(df)
    return df


def _process_single_dataset(
    dataset_key: str,
    df_source: pd.DataFrame,
    source_format: str,
    df_master: pd.DataFrame,
    expected_periods: Optional[List[str]],
    impute_mode: str,
    round_decimals: int,
    run_dir: Path,
    run_id: str,
    extra_meta: Dict[str, object],
    include_empty_facilities: bool = False,
) -> dict:
    cfg = DATASETS[dataset_key]
    print("\n" + "=" * 70)
    print(f"PROCESSING DATASET: {cfg['label']} ({cfg['uid']})")
    print("=" * 70)

    if source_format == "long":
        df_wide, period_cols = pivot_long_to_wide(
            df_source, expected_periods=expected_periods
        )
    else:
        df_wide, period_cols = standardize_wide_df(df_source)

    print(f"  Wide table shape before IMNID filter: {df_wide.shape}")
    print(f"  Periods ({len(period_cols)}): {period_cols[0] if period_cols else 'none'} .. {period_cols[-1] if period_cols else 'none'}")

    # Map MOH -> IMNID facility names and attach canonical Regions
    df_raw_mapped, coverage_df = map_facilities_and_regions(
        df_wide=df_wide,
        period_cols=period_cols,
        df_master=df_master,
        include_missing_imnid_rows=include_empty_facilities,
    )
    matched_cnt = int((coverage_df["Data Status"] == "matched").sum())
    print(f"  IMNID facilities matched with analytics data: {matched_cnt} / {len(df_master)}")

    # Impute empty cells (NaN) with prior-months average; explicit 0s stay 0!
    df_imputed, imputation_audit = impute_empty_with_prior_average(
        df=df_raw_mapped,
        period_cols=period_cols,
        denominator_mode=impute_mode,
        round_decimals=round_decimals,
    )
    imp_cnt = (
        int((imputation_audit["Status"] == "imputed").sum())
        if not imputation_audit.empty
        else 0
    )
    skip_cnt = (
        int((imputation_audit["Status"] != "imputed").sum())
        if not imputation_audit.empty
        else 0
    )
    print(f"  Empty cells imputed via prior-months average: {imp_cnt} (skipped w/ no prior data: {skip_cnt})")

    # Tag canonical 'source' column ('EMR' or 'DHIS') as trailing column
    master_source_map = {}
    if "source" in df_master.columns:
        for _, mrow in df_master.iterrows():
            src_val = str(mrow.get("source", "")).strip().upper()
            if src_val in ("EMR", "DHIS"):
                master_source_map[normalize_facility_name(mrow.get("IMNID Facility", ""))] = src_val

    df_raw_mapped = add_source_column_to_dataframe(df_raw_mapped, master_source_map)
    df_imputed = add_source_column_to_dataframe(df_imputed, master_source_map)
    src_counts = df_imputed["source"].value_counts().to_dict() if not df_imputed.empty else {}
    print(f"  Source tagging (EMR/DHIS): {src_counts}")

    paths = export_dataset_outputs(
        run_dir=run_dir,
        dataset_key=dataset_key,
        dataset_label=cfg["label"],
        value_label=cfg["value_label"],
        data_element_uid=cfg["uid"],
        df_raw_mapped=df_raw_mapped,
        df_imputed=df_imputed,
        imputation_audit=imputation_audit,
        coverage_df=coverage_df,
        period_cols=period_cols,
        run_id=run_id,
        extra_metadata=extra_meta,
    )
    print(f"  Saved finalized Excel: {paths['excel']}")

    return {
        "df_raw_mapped": df_raw_mapped,
        "df_imputed": df_imputed,
        "imputation_audit": imputation_audit,
        "coverage_df": coverage_df,
        "period_cols": period_cols,
        "paths": paths,
    }


def _tag_standalone_files(files: List[Path], df_master: pd.DataFrame) -> int:
    """Update the 'source' (EMR/DHIS) column in-place on arbitrary Excel/CSV files."""
    master_source_map = {}
    if "source" in df_master.columns:
        for _, mrow in df_master.iterrows():
            src_val = str(mrow.get("source", "")).strip().upper()
            if src_val in ("EMR", "DHIS"):
                master_source_map[normalize_facility_name(mrow.get("IMNID Facility", ""))] = src_val

    updated = 0
    for fpath in files:
        if not fpath.exists():
            print(f"[warn] File not found: {fpath}")
            continue
        suffix = fpath.suffix.lower()
        if suffix in (".xlsx", ".xls"):
            df = pd.read_excel(fpath)
            out = add_source_column_to_dataframe(df, master_source_map)
            tmp = fpath.with_name(f".{fpath.stem}_tmp{fpath.suffix}")
            out.to_excel(tmp, index=False)
            tmp.replace(fpath)
        elif suffix == ".csv":
            df = pd.read_csv(fpath)
            out = add_source_column_to_dataframe(df, master_source_map)
            tmp = fpath.with_name(f".{fpath.stem}_tmp{fpath.suffix}")
            out.to_csv(tmp, index=False, encoding="utf-8")
            tmp.replace(fpath)
        else:
            print(f"[warn] Skipping unsupported file type: {fpath}")
            continue

        counts = out["source"].value_counts().to_dict() if "source" in out.columns else {}
        print(f"[OK] Tagged {fpath} ({len(out)} rows) -> {counts}")
        updated += 1
    print(f"\nDone! Updated {updated} file(s).")
    return 0


def main() -> int:
    args = parse_args()

    # 1. Load master facility-region-source mapping
    if not args.mapping_file.exists():
        raise FileNotFoundError(f"Master mapping file not found: {args.mapping_file}")
    df_master = load_master_mapping(args.mapping_file)

    emr_uids, emr_names = load_emr_definitions()
    print(f"[source] Loaded {len(emr_uids)} canonical EMR facility UIDs and {len(emr_names)} normalized aliases.")

    # Standalone source-tagging mode (replaces legacy update_aggregated_source.py)
    if args.tag_source_files:
        return _tag_standalone_files(args.tag_source_files, df_master)

    run_id, run_dir = create_run_dir(args.run_tag)
    print("=" * 70)
    print(f"IMNID MATERNAL & NEWBORN UNIFIED PIPELINE — Run ID: {run_id}")
    print("=" * 70)
    print(f"[config] Loaded master mapping ({len(df_master)} IMNID facilities) from {args.mapping_file}")

    offline_inputs = {
        "maternal": args.maternal_input,
        "newborn": args.newborn_input,
    }
    is_offline = any(p is not None for p in offline_inputs.values())
    needs_dhis2 = (not is_offline) or (args.smart_map_only and args.org_units_file is None)

    client: Optional[DHIS2Client] = None
    df_org_units: Optional[pd.DataFrame] = None
    smart_audit = pd.DataFrame()

    # 2. Obtain DHIS2 org units ONLY when actually needed (unmapped facilities,
    #    --refresh-org-units, --smart-map-only, or --fetch-all-org-units).
    #    When all 124 facilities already have verified OrgUnit IDs in master JSON,
    #    we skip downloading all 42,000+ org units and jump straight to analytics!
    missing_uid_count = (
        df_master["OrgUnit ID"].isna()
        | (df_master["OrgUnit ID"].astype(str).str.strip() == "")
    ).sum()
    needs_org_unit_catalog = (
        args.org_units_file is not None
        or args.smart_map_only
        or args.refresh_org_units
        or args.fetch_all_org_units
        or missing_uid_count > 0
    )

    if args.org_units_file is not None:
        print(f"[org-units] Loading org units from local file: {args.org_units_file}")
        df_org_units = _load_org_units_from_file(args.org_units_file)
    elif needs_dhis2:
        username = args.username
        password = args.password
        if not username:
            username = input("DHIS2 Username: ").strip()
        if not password:
            password = getpass.getpass("DHIS2 Password: ")

        client = DHIS2Client(
            base_url=args.dhis2_url,
            username=username,
            password=password,
        )
        client.login()

        if needs_org_unit_catalog:
            df_org_units = client.fetch_all_org_units(
                cache_path=ORG_UNITS_CACHE_FILE,
                use_cache=not args.refresh_org_units,
            )
        else:
            print(
                f"[fast-path] All {len(df_master)} facilities already have verified OrgUnit IDs — "
                "skipping full 42k org-unit download!"
            )
    elif ORG_UNITS_CACHE_FILE.exists() and needs_org_unit_catalog:
        print(f"[org-units] Using cached org units from {ORG_UNITS_CACHE_FILE}")
        df_org_units = pd.read_excel(ORG_UNITS_CACHE_FILE)

    # 3. Run Smart Facility Mapping whenever we have the DHIS2 org unit catalog
    if df_org_units is not None and not df_org_units.empty:
        print("\n" + "=" * 70)
        print("SMART FACILITY MAPPING (resolving all 124 IMNID facilities)")
        print("=" * 70)
        df_master, smart_audit = resolve_facility_mappings(
            df_master=df_master,
            df_org_units=df_org_units,
            min_match_score=args.min_match_score,
        )
        audit_path = run_dir / "smart_mapping_audit.xlsx"
        with pd.ExcelWriter(audit_path, engine="openpyxl") as writer:
            smart_audit.to_excel(writer, sheet_name="Smart_Matches_Audit", index=False)
            df_master.to_excel(writer, sheet_name="Updated_Master_Mapping", index=False)
        print(f"[smart-map] Saved audit report to: {audit_path}")

        if not smart_audit.empty:
            accepted_cnt = int(smart_audit["Accepted"].sum())
            rejected_cnt = len(smart_audit) - accepted_cnt
            print(
                f"[smart-map] Newly evaluated: {len(smart_audit)} | "
                f"Accepted (>={args.min_match_score}): {accepted_cnt} | "
                f"Needs manual review: {rejected_cnt}"
            )
            for _, arow in smart_audit.iterrows():
                tag = "MATCH" if arow["Accepted"] else "REVIEW"
                print(
                    f"  [{tag:6s} {arow['Score']:.3f}] {arow['IMNID Facility']} "
                    f"-> {arow['Matched MOH Facility']} ({arow['Matched DHIS2 Region']})"
                )

        if args.save_smart_matches:
            df_master = add_source_column_to_dataframe(df_master)
            save_master_mapping(df_master, args.mapping_file)
            print(f"[smart-map] Persisted updated mappings back to {args.mapping_file}")

    if args.smart_map_only:
        sync_latest_dir(run_dir)
        print("\n[DONE] Smart-map-only run completed.")
        return 0

    # 4. Acquire & process Maternal and Newborn data
    end_period = args.end_period or current_ethiopian_period()
    periods = generate_monthly_periods(args.start_period, end_period)
    results: Dict[str, dict] = {}
    extra_meta = {
        "Mode": "offline" if is_offline else "dhis2_live",
        "Impute Mode": args.impute_mode,
        "Round Decimals": args.round_decimals,
        "Min Smart Match Score": args.min_match_score,
    }

    if is_offline:
        for key in args.datasets:
            in_path = offline_inputs.get(key)
            if in_path is None:
                continue
            df_src, fmt = load_analytics_file(in_path)
            results[key] = _process_single_dataset(
                dataset_key=key,
                df_source=df_src,
                source_format=fmt,
                df_master=df_master,
                expected_periods=None,
                impute_mode=args.impute_mode,
                round_decimals=args.round_decimals,
                run_dir=run_dir,
                run_id=run_id,
                extra_meta={**extra_meta, "Source File": str(in_path)},
                include_empty_facilities=args.include_empty_facilities,
            )
    else:
        assert client is not None
        if df_org_units is not None and not df_org_units.empty:
            ou_lookup = build_org_unit_lookup(df_org_units)
        else:
            # Build fast lookup directly from master mapping JSON (zero extra API calls!)
            ou_lookup = {}
            for _, mrow in df_master.iterrows():
                uid = str(mrow.get("OrgUnit ID", "")).strip()
                if uid:
                    ou_lookup[uid] = {
                        "OrgUnit Name": str(mrow.get("MOH Facility Name", "")).strip(),
                        "Level": mrow.get("OrgUnit Level"),
                        "DHIS2 Region": str(mrow.get("Region", "")).strip(),
                        "DHIS2 Zone": "",
                        "Parent Name": "",
                    }

        if args.fetch_all_org_units:
            assert df_org_units is not None
            target_uids = df_org_units["OrgUnit ID"].dropna().astype(str).tolist()
        else:
            target_uids = [
                uid
                for uid in df_master["OrgUnit ID"].dropna().astype(str).tolist()
                if uid.strip()
            ]
            if not target_uids:
                raise RuntimeError(
                    "No resolved OrgUnit IDs found in master mapping. "
                    "Check DHIS2 org unit download or smart_mapping_audit.xlsx."
                )

        # Fetch each selected indicator cleanly in targeted batches (~1 request per indicator!)
        raw_snapshots: List[pd.DataFrame] = []
        for key in args.datasets:
            uid = DATASETS[key]["uid"]
            print("\n" + "=" * 70)
            print(
                f"FAST DHIS2 ANALYTICS FETCH: {DATASETS[key]['label']} ({uid}) — "
                f"{len(target_uids)} org units, periods {periods[0]}..{periods[-1]}"
            )
            print("=" * 70)

            df_sub = client.fetch_analytics(
                data_element_uids=[uid],
                periods=periods,
                org_unit_ids=target_uids,
                org_unit_lookup=ou_lookup,
                batch_size=args.batch_size,
            )
            df_sub["Dataset"] = key
            raw_snapshots.append(df_sub)

            results[key] = _process_single_dataset(
                dataset_key=key,
                df_source=df_sub,
                source_format="long",
                df_master=df_master,
                expected_periods=periods,
                impute_mode=args.impute_mode,
                round_decimals=args.round_decimals,
                run_dir=run_dir,
                run_id=run_id,
                extra_meta=extra_meta,
                include_empty_facilities=args.include_empty_facilities,
            )

        if raw_snapshots:
            raw_snapshot = run_dir / "raw_dhis2_analytics.xlsx"
            pd.concat(raw_snapshots, ignore_index=True).to_excel(raw_snapshot, index=False)
            print(f"[DHIS2] Saved raw analytics snapshot to {raw_snapshot}")

    # 5. Update outputs/latest/ and log to run_history.csv
    latest_dir = sync_latest_dir(run_dir)

    history_record = {
        "run_id": run_id,
        "timestamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "offline" if is_offline else "dhis2_live",
        "datasets": ",".join(results.keys()),
        "start_period": args.start_period,
        "end_period": end_period,
        "master_facilities": len(df_master),
        "smart_matched": int(smart_audit["Accepted"].sum()) if not smart_audit.empty else 0,
        "maternal_rows": len(results["maternal"]["df_imputed"]) if "maternal" in results else 0,
        "maternal_imputed_cells": (
            int((results["maternal"]["imputation_audit"]["Status"] == "imputed").sum())
            if "maternal" in results and not results["maternal"]["imputation_audit"].empty
            else 0
        ),
        "newborn_rows": len(results["newborn"]["df_imputed"]) if "newborn" in results else 0,
        "newborn_imputed_cells": (
            int((results["newborn"]["imputation_audit"]["Status"] == "imputed").sum())
            if "newborn" in results and not results["newborn"]["imputation_audit"].empty
            else 0
        ),
        "run_dir": str(run_dir),
    }
    history_path = append_run_history(history_record)

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print(f"  Run snapshot: {run_dir}")
    print(f"  Latest copy:  {latest_dir}")
    print(f"  Run history:  {history_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
