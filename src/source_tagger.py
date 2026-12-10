"""Self-contained EMR / DHIS source tagger for IMNID aggregated Maternal & Newborn data.

Contains the canonical 40 EMR facility UIDs and normalized names (both IMNID and MOH
spellings), plus support for per-facility overrides in `config/facility_master_mapping.json`.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, Optional, Set, Tuple

import pandas as pd

EMR_SOURCE_VALUE = "EMR"
DHIS_SOURCE_VALUE = "DHIS"

# Canonical 40 EMR facility UIDs (IMNID / DHIS2)
EMR_FACILITY_UIDS: Set[str] = {
    "loQZU0vALqo",  # Adare GH, Sidama
    "Q6ryvdOY3Tj",  # Tula Primary Hospital, Sidama
    "CfL31DPU5Eb",  # Adama Teaching Hospital, Oromia
    "WrD6FsDkAF6",  # Batu Primary Hospital, Oromia
    "WNzF8NcSHLu",  # Olenchity Primary Hospital, Oromia
    "JlNXtEkqfJ8",  # Meki Primary Hospital, Oromia
    "buStr4TunLa",  # Karamara General Hospital, Somali
    "QSD7RkcT8v2",  # Axum Referral Hospital, Tigray
    "D1a4DrXEGPF",  # Debrebirhan CSH, Amhara
    "yhH6cXWdGgT",  # Ambo University Hospital, Oromia
    "LuXDPODTBVh",  # Asela Teaching Hospital, Oromia
    "IP5mCltffNG",  # Shashamane Specialized Comprehensive Hospital, Oromia
    "UrdAYM1Z5w7",  # Dubti General Hospital, Afar
    "QoQssoAUIn5",  # Dessie CSH, Amhara
    "jXTk8GkzArw",  # Seka Primary Hospital, Oromia
    "fHT8HK859Q3",  # Huruta Primary Hospital, Oromia
    "DB29RMlNcr7",  # Boru Meda GH, Amhara
    "S72N5u42wZc",  # Leku General Hospital, Sidama
    "YeptWd807Y2",  # Welkite University Specialized Teaching Hospital, Central Ethiopia
    "w3aUD8WPHHw",  # Dilla Referral Hospital, South Ethiopia
    "EUio2L3dNOP",  # Halaba GH, Central Ethiopia
    "YXgUPsWfgNP",  # Arba Minch General Hospital, South Ethiopia
    "Ow1MytcQlji",  # Butajira GH, Central Ethiopia
    "rZ5P1AZXKGK",  # Nigist Eleni M/M/referral Hospital, Central Ethiopia
    "hbNAUaCyXI6",  # Sawla General Hospital, South Ethiopia
    "AUK2ZCPXCFg",  # Gebre Tsadik Shawo GH, South West Ethiopia
    "dyUM2FpvaOR",  # Aleta Wondo PH, Sidama
    "ybIXnHE6CkC",  # Jigjiga University Sultan Sheikh Hasan Yabare CSH, Somali
    "xmRmQUL2u4k",  # Mekanselam General Hospital, Amhara
    "ujGhJuLrKXZ",  # Bichena Primary Hospital, Amhara
    "oAhoZeRM5tq",  # Debrework Primary Hospital, Amhara
    "o9Yf0GS7Wvv",  # Mertolemariam Primary Hospital, Amhara
    "VeEl93mPFTa",  # Shegaw Motta General Hospital, Amhara
    "q1nS5FepsAc",  # Sandafa Primary Hospital, Oromia
    "zZX1fb4TFRb",  # Chancho General Hospital, Oromia
    "tGfSW4Oqklo",  # Bedelle General Hospital, Oromia
    "bFoLNRLDmZx",  # MukaTuri Primary Hospital, Oromia
    "NtUBBurMHCO",  # Setema Primary Hospital, Oromia
    "gGsCnE1icNg",  # Mekaneysus Primary Hospital, Amhara
    "bDywzil2eEU",  # Kemessie General Hospital, Amhara
}

# Canonical normalized EMR facility names (lowercase, single spaces — IMNID + MOH spellings)
EMR_FACILITY_NAMES_NORM: Set[str] = {
    # Adare GH
    "adare gh", "adare general hospital", "adare primary hospital",
    # Tula Primary Hospital
    "tula primary hospital", "tula ph", "tula hirecha_phcu",
    # Adama Teaching Hospital
    "adama teaching hospital", "adama referral hospital", "adama general hospital",
    "adama hospital", "adama rh", "adama general hospital & medical college",
    "adama hospital medical college",
    # Batu Primary Hospital
    "batu primary hospital", "batu ph", "batu gh", "batu general hospital",
    # Olenchity Primary Hospital
    "olenchity primary hospital", "olenchiti primary hospital", "olenchity ph", "olenchiti ph",
    # Meki Primary Hospital
    "meki primary hospital", "meki ph",
    # Karamara General Hospital
    "karamara general hospital", "karamara gh",
    # Axum Referral Hospital
    "axum referral hospital", "axum referal hospital", "axum hospital",
    "aksum university comprehensive speciazed hospital",
    "aksum university comprehensive specialized hospital",
    # Debrebirhan CSH
    "debrebirhan csh", "debre birhan csh", "debreberhan csh",
    "debre birhan comprehensive specialized hospital",
    # Ambo University Hospital
    "ambo university hospital", "ambo university referral hospital",
    "ambo university general hospital",
    # Asela Teaching Hospital
    "asela teaching hospital", "asela referral hospital", "assela teaching hospital",
    "arsi university asella general hospital",
    # Shashamane Specialized Comprehensive Hospital
    "shashamane specialized comprehensive hospital",
    "shashamane comprehensive specialized hospital",
    "shashemene comprehensive specialized hospital",
    "shashamane csh", "shashamane specialized hospital",
    # Dubti General Hospital
    "dubti general hospital", "dubti gh", "dubti referral hospital",
    # Dessie CSH
    "dessie csh", "dessie comprehensive specialized hospital",
    "dessie comperhesive specialized hospital",
    # Seka Primary Hospital
    "seka primary hospital", "seka ph", "seka chekorsa primary hospital",
    # Huruta Primary Hospital
    "huruta primary hospital", "huruta ph",
    # Boru Meda GH
    "boru meda gh", "boru meda general hospital", "borumeda general hospital",
    # Leku General Hospital
    "leku general hospital", "leku gh",
    # Welkite University Specialized Teaching Hospital
    "welkite university specialized teaching hospital",
    "welkite specialized teaching hospital", "welkite university csh",
    "welkite university comprehensive specialized hospital",
    # Dilla Referral Hospital
    "dilla referral hospital", "dilla rh", "dilla university teaching general hospital",
    # Halaba GH
    "halaba gh", "halaba general hospital", "halaba kulito general hospital",
    # Arba Minch General Hospital
    "arba minch general hospital", "arba minch gh", "arbaminch general hospital",
    # Butajira GH
    "butajira gh", "butajira general hospital",
    # Nigist Eleni M/M/referral Hospital
    "nigist eleni m/m/referral hospital", "nigist eleni mm referral hospital",
    "nigist eleni referral hospital",
    "wachemo university nigist eleni mohammed memorial comprehensive specialized hospital",
    # Sawla General Hospital
    "sawla general hospital", "sawla general general hospital", "sawla gh",
    # Gebre Tsadik Shawo GH
    "gebre tsadik shawo gh", "gebre tsadik shawo general hospital",
    "bonga gebretsadik shawo general hospital",
    # Aleta Wondo PH
    "aleta wondo ph", "aleta wondo primary hospital", "aleta wondo general hospital",
    # Jigjiga University CSH
    "jigjiga university sultana shake hassen yebere comprehensive specialized hospital",
    "jigjiga university sultana shake hassen yebere csh",
    "jigjiga university sultana shake hassen yebere general hospital",
    "jigjiga university sultana shake hassen yebere referral hospital",
    "jigjiga university sultana shake hassen yebere specialized hospital",
    "jigjiga university sultan sheikh hasan yabare comprhensive specialized hospital",
    "jigjiga university sultan sheikh hasan yabare comprehensive specialized hospital",
    # Mekanselam General Hospital
    "mekanselam general hospital", "mekanselam gh",
    "mekaneselam general hospital", "mekaneselam gh",
    # Bichena Primary Hospital
    "bichena primary hospital", "bichena ph", "bichena hospital",
    # Debrework Primary Hospital
    "debrework primary hospital", "debrwork primary hospital", "deberework primary hospital",
    "debre work primary hospital", "debrework ph", "debrwork ph", "deberework ph",
    "debrework hospital", "debrwork hospital",
    # Mertolemariam Primary Hospital
    "mertolemariam hospital", "mertolemariam primary hospital", "mertolemariam ph",
    "mertole mariam hospital", "mertole mariam primary hospital",
    "mertulemariam hospital", "mertulemariam primary hospital", "mertulemariam ph",
    "mertule mariam hospital", "mertule mariam primary hospital",
    # Shegaw Motta General Hospital
    "shegaw motta general hospital", "shegaw motta general", "shegaw motta gh",
    "shegaw mota general hospital", "shegaw mota general", "shegaw mota gh",
    "motta general hospital", "motta gh",
    # Sandafa Primary Hospital
    "sandafa primary hospital", "sandafa ph", "sendafa primary hospital", "sendafa ph",
    # Chancho General Hospital
    "chancho general hospital", "chancho gh", "chancho primary hospital", "chancho ph",
    # Bedelle General Hospital
    "bedelle general hospital", "bedelle gh", "bedele general hospital", "bedele gh",
    # MukaTuri Primary Hospital
    "mukaturi primary hospital", "muka turi primary hospital",
    "muke turi primary hospital", "mukaturi ph", "muka turi ph",
    # Setema Primary Hospital
    "setema primary hospital", "setema ph", "setema hp",
    # Mekaneysus Primary Hospital
    "mekaneysus primary hospital", "mekaneysus ph",
    "mekane eyesus primary hospital", "mekane eyesus ph",
    "mekaneiyesus primary hospital", "mekaneiyesus ph",
    # Kemessie General Hospital
    "kemessie general hospital", "kemessie gh",
    "kemise general hospital", "kemise gh",
    "kemisse general hospital", "kemisse gh",
    "kemissie general hospital", "kemissie gh",
}

FACILITY_NAME_CANDIDATES = (
    "IMNID Facility",
    "MOH Facility Name",
    "org_unit_name",
    "orgUnit_name",
    "orgUnitName",
    "Organisation Unit Name",
    "facility_name",
    "facility",
    "Hospital Name",
)

UID_CANDIDATES = (
    "OrgUnit ID",
    "Org Unit ID",
    "orgUnit",
    "orgUnit_uid",
    "facility_uid",
    "dhis2_uid",
)


def normalize_facility_name(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def load_emr_definitions() -> Tuple[Set[str], Set[str]]:
    """Return built-in canonical (emr_uids, emr_normalized_names)."""
    return set(EMR_FACILITY_UIDS), set(EMR_FACILITY_NAMES_NORM)


def classify_facility_source(
    facility_names: Iterable[object] = (),
    facility_uid: object = "",
    emr_uids: Optional[Set[str]] = None,
    emr_names: Optional[Set[str]] = None,
    explicit_override: object = None,
) -> str:
    """Classify a facility as 'EMR' or 'DHIS'."""
    if explicit_override is not None and not (
        isinstance(explicit_override, float) and pd.isna(explicit_override)
    ):
        ov = str(explicit_override).strip().upper()
        if ov in (EMR_SOURCE_VALUE, DHIS_SOURCE_VALUE):
            return ov

    uids = EMR_FACILITY_UIDS if emr_uids is None else emr_uids
    names = EMR_FACILITY_NAMES_NORM if emr_names is None else emr_names

    uid = str(facility_uid or "").strip()
    if uid and uid in uids:
        return EMR_SOURCE_VALUE

    for name in facility_names:
        norm = normalize_facility_name(name)
        if norm and norm in names:
            return EMR_SOURCE_VALUE

    return DHIS_SOURCE_VALUE


def _find_matching_columns(columns, candidates) -> list[str]:
    found = []
    lower_map = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in columns and cand not in found:
            found.append(cand)
        else:
            hit = lower_map.get(cand.lower())
            if hit is not None and hit not in found:
                found.append(hit)
    return found


def add_source_column_to_dataframe(
    df: pd.DataFrame,
    master_source_map: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Attach canonical trailing `source` ('EMR' or 'DHIS') column to a DataFrame.

    Checks in order:
      1. Canonical EMR UIDs & normalized IMNID/MOH names in this module
      2. Optional `master_source_map` overrides from `config/facility_master_mapping.json`
      3. Defaults to 'DHIS'
    """
    if df is None or df.empty:
        out = df.copy() if df is not None else pd.DataFrame()
        if "source" not in out.columns:
            out["source"] = pd.Series(dtype=str)
        return out

    result = df.copy()
    name_cols = _find_matching_columns(result.columns, FACILITY_NAME_CANDIDATES)
    uid_cols = _find_matching_columns(result.columns, UID_CANDIDATES)

    # Drop any case-variant duplicate 'source' column before writing canonical 'source'
    existing_source_cols = [
        c for c in result.columns if str(c).strip().lower() == "source"
    ]
    if existing_source_cols:
        result = result.drop(columns=existing_source_cols)

    sources = []
    for _, row in result.iterrows():
        names = [row[c] for c in name_cols]
        uid = next((str(row[c]).strip() for c in uid_cols if str(row[c]).strip()), "")

        src = classify_facility_source(facility_names=names, facility_uid=uid)

        if src != EMR_SOURCE_VALUE and master_source_map:
            for nm in names:
                override = master_source_map.get(normalize_facility_name(nm))
                if override == EMR_SOURCE_VALUE:
                    src = EMR_SOURCE_VALUE
                    break

        sources.append(src)

    result["source"] = sources
    cols = [c for c in result.columns if c != "source"] + ["source"]
    return result[cols]
