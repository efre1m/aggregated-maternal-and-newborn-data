"""Configuration and Ethiopian Calendar period utilities for the IMNID pipeline."""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from dotenv import load_dotenv

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = BASE_DIR / "config"
CACHE_DIR = BASE_DIR / "cache"
OUTPUTS_DIR = BASE_DIR / "outputs"
RUNS_DIR = OUTPUTS_DIR / "runs"
LATEST_DIR = OUTPUTS_DIR / "latest"

MASTER_MAPPING_FILE = CONFIG_DIR / "facility_master_mapping.json"
MASTER_MAPPING_EXCEL = CONFIG_DIR / "facility_master_mapping.xlsx"
ORG_UNITS_CACHE_FILE = CACHE_DIR / "dhis2_org_units_cache.xlsx"
RUN_HISTORY_FILE = OUTPUTS_DIR / "run_history.csv"


def load_master_mapping(path: Path = MASTER_MAPPING_FILE) -> pd.DataFrame:
    """Load the master facility-region-source mapping from JSON (tracked) or Excel."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as fh:
            records = json.load(fh)
        return pd.DataFrame(records)
    return pd.read_excel(path)


def save_master_mapping(
    df: pd.DataFrame,
    path: Path = MASTER_MAPPING_FILE,
    also_export_excel: bool = False,
) -> Path:
    """Save the master mapping to clean, git-diffable JSON (or Excel if path is .xlsx)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        clean_df = df.where(pd.notna(df), None)
        records = clean_df.to_dict(orient="records")
        with path.open("w", encoding="utf-8") as fh:
            json.dump(records, fh, indent=2, ensure_ascii=False)
        if also_export_excel:
            df.to_excel(path.with_suffix(".xlsx"), index=False)
    else:
        df.to_excel(path, index=False)
    return path

# Load .env from project root if present
load_dotenv(BASE_DIR / ".env")

# DHIS2 Configuration
DEFAULT_DHIS2_URL = os.getenv("DHIS2_URL", "https://dhis.moh.gov.et").rstrip("/")
DEFAULT_DHIS2_USERNAME = os.getenv("DHIS2_USERNAME", "")
DEFAULT_DHIS2_PASSWORD = os.getenv("DHIS2_PASSWORD", "")

# DHIS2 Data Element UIDs
DATASETS = {
    "maternal": {
        "uid": "lzhOxCHJMOV",
        "label": "Maternal (Total Births)",
        "short_name": "maternal",
        "value_label": "Total Births",
    },
    "newborn": {
        "uid": "wYCdkaukhi6",
        "label": "Newborn (NICU Admissions)",
        "short_name": "newborn",
        "value_label": "NICU Admissions",
    },
}

# Default start period in Ethiopian Calendar (2017-07 EC ≈ March 2025)
DEFAULT_START_PERIOD = "201707"

# Default batch size for analytics requests
DEFAULT_BATCH_SIZE = 200


def gregorian_to_ethiopian(date: dt.date) -> Tuple[int, int, int]:
    """Convert a Gregorian date to Ethiopian Calendar (year, month, day).

    Ethiopian months 1..12 have 30 days each; month 13 (Pagume) has 5 or 6 days.
    """
    # Convert Gregorian date to Julian Day Number (JDN)
    a = (14 - date.month) // 12
    y = date.year + 4800 - a
    m = date.month + 12 * a - 3
    jdn = (
        date.day
        + (153 * m + 2) // 5
        + 365 * y
        + y // 4
        - y // 100
        + y // 400
        - 32045
    )

    # Ethiopian calendar epoch in JDN: August 29, 8 CE (Julian) = 1724221
    ethiopian_epoch = 1724221
    r = (jdn - ethiopian_epoch) % 1461
    n = (r % 365) + 365 * (r // 1460)

    eth_year = (
        4 * ((jdn - ethiopian_epoch) // 1461)
        + (r // 365)
        - (r // 1460)
        + 1
    )
    eth_month = (n // 30) + 1
    eth_day = (n % 30) + 1
    return eth_year, eth_month, eth_day


def current_ethiopian_period(reference_date: Optional[dt.date] = None) -> str:
    """Return the current Ethiopian Calendar monthly period as YYYYMM (months 01..12)."""
    ref = reference_date or dt.date.today()
    eth_year, eth_month, _ = gregorian_to_ethiopian(ref)
    # DHIS2 monthly periods are 01..12; Pagume (13) maps to month 12
    eth_month = min(eth_month, 12)
    return f"{eth_year}{eth_month:02d}"


def generate_monthly_periods(
    start_period: str = DEFAULT_START_PERIOD,
    end_period: Optional[str] = None,
) -> List[str]:
    """Generate inclusive list of YYYYMM monthly periods (months 01..12)."""
    end = end_period or current_ethiopian_period()
    sy, sm = int(start_period[:4]), int(start_period[4:6])
    ey, em = int(end[:4]), int(end[4:6])

    if (sy, sm) > (ey, em):
        raise ValueError(
            f"start_period ({start_period}) cannot be after end_period ({end})"
        )

    periods: List[str] = []
    year, month = sy, sm
    while (year, month) <= (ey, em):
        periods.append(f"{year}{month:02d}")
        month += 1
        if month > 12:
            month = 1
            year += 1
    return periods


# Canonical IMNID Region names used across reports
CANONICAL_REGIONS = {
    "afar": "Afar",
    "amhara": "Amhara",
    "central ethiopia": "Central Ethiopia",
    "oromia": "Oromia",
    "oromiya": "Oromia",
    "sidama": "Sidama",
    "south ethiopia": "South Ethiopia",
    "south west ethiopia": "South West Ethiopia",
    "southwest ethiopia": "South West Ethiopia",
    "south west ethiopia peoples": "South West Ethiopia",
    "somali": "Somali",
    "tigray": "Tigray",
    "addis ababa": "Addis Ababa",
    "benishangul": "Benishangul-Gumuz",
    "dire dawa": "Dire Dawa",
    "gambella": "Gambella",
    "gambela": "Gambella",
    "harari": "Harari",
}


def normalize_region_name(raw_region: Optional[str]) -> Optional[str]:
    """Normalize a DHIS2 Level-2 region org unit name to canonical IMNID Region name."""
    if not raw_region or not isinstance(raw_region, str):
        return None
    cleaned = raw_region.strip().lower()
    # Strip common DHIS2 suffixes like "regional health bureau", "rhb", "region"
    for suffix in (
        " regional health bureau",
        " health bureau",
        " region",
        " rhb",
        " city administration",
        " peoples",
    ):
        cleaned = cleaned.replace(suffix, "")
    cleaned = " ".join(cleaned.split())
    if cleaned in CANONICAL_REGIONS:
        return CANONICAL_REGIONS[cleaned]
    for key, canonical in CANONICAL_REGIONS.items():
        if key in cleaned:
            return canonical
    return raw_region.strip()
