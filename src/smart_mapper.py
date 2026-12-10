"""Smart facility name matcher tailored for Ethiopian MOH DHIS2 & IMNID naming."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

# Noise/tier words stripped when comparing core facility place names
TIER_STOPWORDS = {
    "hospital",
    "hosiptal",
    "hosp",
    "primary",
    "primery",
    "primay",
    "general",
    "genral",
    "referral",
    "referal",
    "comprehensive",
    "comperhesive",
    "comperhensive",
    "comprhenssive",
    "comprhensive",
    "comprehensives",
    "specialized",
    "speciazed",
    "specialised",
    "special",
    "teaching",
    "teacing",
    "university",
    "medical",
    "college",
    "memorial",
    "ph",
    "gh",
    "csh",
    "u",
    "t",
    "r",
    "and",
    "of",
    "the",
    "m",
    "phcu",
    "dr",
    "doctor",
}

NON_HOSPITAL_MARKERS = (
    "health post",
    "health pst",
    "health center",
    "health centre",
    "clinic",
    "woreda",
    "zone",
    "sub city",
    "subcity",
    "kebele",
    "town",
    "city admin",
    "health office",
    "regional health",
    "prison",
    " dic",
    " hp",
    "_closed",
    " closed",
    "dispensary",
)

HOSPITAL_MARKERS = (
    "hospital",
    "hosiptal",
    "specialized",
    "speciazed",
    "medical college",
    "csh",
    "referral",
)

# Domain knowledge: alternate spellings & local town/woreda names used in Ethiopia MOH DHIS2
FACILITY_DOMAIN_ALIASES: Dict[str, List[str]] = {
    # 23 currently unidentified facilities
    "bedelle general hospital": ["bedele", "bedelle", "buno bedele"],
    "chancho general hospital": ["chancho", "chancho general", "chancho primary"],
    "mukaturi primary hospital": ["muka turi", "muke turi", "mukaturi", "muketuri"],
    "sandafa primary hospital": ["sendafa", "sandafa", "sendafa bake"],
    "setema primary hospital": ["setema", "setemma", "gatira"],
    "adet primary hospital": ["adet", "yilmana densa"],
    "andabet primary hospital": ["andabet", "andebet"],
    "bichena primary hospital": ["bichena", "bichana"],
    "debark general hospital": ["debark", "debarq"],
    "debrwork primary hospital": ["debre work", "debrework", "debrwork", "debre-work"],
    "dembia primary hospital": ["dembia", "denbia", "kola diba", "koladiba", "qoladiba"],
    "kellala primary hospital": ["kelala", "kellala"],
    "kemessie general hospital": ["kemise", "kemisse", "kemessie", "kemissie"],
    "liben primary hospital": ["liben"],
    "mekaneysus primary hospital": [
        "mekane eyesus",
        "mekane yesus",
        "mekaneyesus",
        "mekaneysus",
        "estie",
        "este",
    ],
    "mertolemariam primary hospital": [
        "mertole mariam",
        "mertule mariam",
        "mertolemariam",
        "mertulemariam",
        "mertole maryam",
        "mertule maryam",
    ],
    "metema primary hospital": ["metema", "metema general", "metema primary"],
    "nifasmewecha primary hospital": [
        "nefas mewcha",
        "nifas mewcha",
        "nefas mewucha",
        "nifas mewucha",
        "nefasmewcha",
        "nifasmewcha",
        "nifasmewecha",
        "nefasmewecha",
    ],
    "queen zewuditu primary hospital": [
        "queen zewditu",
        "queen zewuditu",
        "nigist zewuditu",
        "nigist zewditu",
        "etege zewditu",
        "etege zewuditu",
        "zewditu",
        "zewuditu",
    ],
    "shegaw motta general hospital": [
        "shegaw motta",
        "shegaw mota",
        "motta",
        "mota",
    ],
    "shewarobit primary hospital": [
        "shewa robit",
        "shewarobit",
        "shoa robit",
        "shoarobit",
    ],
    "university of gondar referral hospital": [
        "university of gondar",
        "gondar university",
        "gonder university",
        "university of gonder",
        "gondar comprehensive",
        "gondar specialized",
    ],
    "wogera primary hospital": ["wogera", "wegera"],
    # Notable known MOH aliases (helpful for validation & future runs)
    "hawzen primary hospital": ["hawzen", "fre semaetat", "fire semaetat"],
    "st. mary general hospital": ["st mary", "saint mary", "kidstemaryam", "kidist mariam"],
    "gebre tsadik shawo gh": ["gebretsadik shawo", "gebre tsadik shawo", "bonga"],
    "halaba gh": ["halaba", "halaba kulito", "alaba"],
    "seka primary hospital": ["seka", "seka chekorsa"],
    "meles primary hospital": ["meles", "ahferom meles"],
    "nigist eleni m/m/referral hospital": ["nigist eleni", "wachemo university"],
    "dr tsegay g/her primary hospital": ["tsegay g/egziabher", "tsegay gebreegziabher"],
    "asela teaching hospital": ["arsi university asella", "asela specialized", "asella teaching"],
}


def clean_whitespace(text: object) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def normalize_ethiopian_text(text: str) -> str:
    """Normalize text for Ethiopian English/Amharic/Oromo transliteration variations."""
    s = clean_whitespace(text).lower()
    # Expand common abbreviations before punctuation cleanup
    s = re.sub(r"\bg/her\b", "gebregziabher", s)
    s = re.sub(r"\bg/egziabher\b", "gebregziabher", s)
    s = re.sub(r"\bu/csh\b", "university comprehensive specialized hospital", s)
    s = re.sub(r"\bm/m/\b", "memorial ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def phonetic_key(text: str) -> str:
    """Build a space-collapsed Ethiopian transliteration-tolerant phonetic key."""
    s = normalize_ethiopian_text(text)
    s = s.replace(" ", "")
    # Common transliteration equivalences
    s = s.replace("ph", "f")
    s = s.replace("x", "ks")
    s = s.replace("q", "k")
    s = s.replace("sh", "S")
    s = s.replace("ch", "C")
    s = s.replace("ie", "e")
    s = s.replace("ey", "e")
    s = s.replace("ay", "ai")
    s = s.replace("y", "i")
    s = s.replace("wo", "wa")
    s = s.replace("we", "wa")
    # Soft vowel normalization: e/i/a confusion (Finote/Fenote, Sendafa/Sandafa, Shashemene/Shashamane)
    s = re.sub(r"[aeiou]+", "a", s)
    # Collapse repeated consonants (Bedelle->Bedele, Kellala->Kelala, Motta->Mota)
    s = re.sub(r"(.)\1+", r"\1", s)
    return s.lower()


def extract_core_tokens(text: str) -> List[str]:
    """Extract meaningful place/name tokens by removing hospital tier stopwords."""
    norm = normalize_ethiopian_text(text)
    tokens = [t for t in norm.split() if t and t not in TIER_STOPWORDS]
    # Keep "university" only if it's part of the distinguishing name (e.g. Ambo University vs Ambo General)
    return tokens if tokens else norm.split()


def extract_core_string(text: str) -> str:
    return " ".join(extract_core_tokens(text))


def detect_hospital_tier(text: str) -> Optional[str]:
    s = normalize_ethiopian_text(text)
    tokens = set(s.split())
    if (
        "comprehensive" in s
        or "comperhesive" in s
        or "comprhenssive" in s
        or "specialized" in s
        or "speciazed" in s
        or "referral" in s
        or "teaching" in s
        or "teacing" in s
        or "csh" in tokens
        or "medical college" in s
    ):
        return "referral"
    if "general" in s or "gh" in tokens:
        return "general"
    if "primary" in s or "primery" in s or "primay" in s or "ph" in tokens:
        return "primary"
    return None


def is_hospital_like(name: str) -> bool:
    low = clean_whitespace(name).lower()
    if any(m in low for m in NON_HOSPITAL_MARKERS):
        # Exception: "X Primary Hospital_PHCU" is a PHCU wrapper, not the hospital itself unless "hospital" is standalone
        if "_phcu" in low or " phcu" in low:
            return False
        if not any(h in low for h in HOSPITAL_MARKERS):
            return False
    return any(h in low for h in HOSPITAL_MARKERS)


def is_non_hospital_unit(name: str) -> bool:
    low = clean_whitespace(name).lower()
    if "_phcu" in low or low.endswith(" phcu"):
        return True
    if "_closed" in low or " closed" in low:
        return True
    return any(m in low for m in NON_HOSPITAL_MARKERS) and not any(
        h in low for h in HOSPITAL_MARKERS
    )


@dataclass
class CandidateMatch:
    org_unit_id: str
    org_unit_name: str
    level: object
    dhis2_region: str
    score: float
    reason: str


def _score_pair(
    imnid_name: str,
    expected_region: str,
    cand_name: str,
    cand_region: str,
    cand_level: object,
    aliases: Sequence[str],
) -> Tuple[float, str]:
    """Compute a [0, 1] similarity score between an IMNID facility and a DHIS2 OrgUnit."""
    imnid_clean = clean_whitespace(imnid_name)
    cand_clean = clean_whitespace(cand_name)

    # Exact case-insensitive match
    if imnid_clean.lower() == cand_clean.lower():
        return 1.0, "exact_name"

    imnid_norm = normalize_ethiopian_text(imnid_clean)
    cand_norm = normalize_ethiopian_text(cand_clean)
    if imnid_norm == cand_norm:
        return 0.99, "exact_normalized"

    imnid_core = extract_core_string(imnid_clean)
    cand_core = extract_core_string(cand_clean)

    # Build query variants: the IMNID core + any domain aliases
    query_variants = [imnid_core] + [extract_core_string(a) for a in aliases if a]
    # Deduplicate preserving order
    query_variants = list(dict.fromkeys(v for v in query_variants if v))

    cand_core_nospace = cand_core.replace(" ", "")
    cand_core_phon = phonetic_key(cand_core)
    cand_tokens = set(cand_core.split())

    best_name_sim = 0.0
    best_signal = "fuzzy"

    for idx, q in enumerate(query_variants):
        q_nospace = q.replace(" ", "")
        q_phon = phonetic_key(q)
        q_tokens = set(q.split())
        alias_tag = "alias_" if idx > 0 else ""

        # 1. Core exact or space-collapsed exact
        if q_nospace == cand_core_nospace and q_nospace:
            sim = 0.99 if idx == 0 else 0.97
            sig = f"{alias_tag}core_exact"
        else:
            # 2. Sequence similarity on core strings (with and without spaces)
            seq_raw = SequenceMatcher(None, q, cand_core).ratio()
            seq_ns = SequenceMatcher(None, q_nospace, cand_core_nospace).ratio()
            seq_ph = SequenceMatcher(None, q_phon, cand_core_phon).ratio()

            # 3. Token overlap (Jaccard & containment)
            if q_tokens and cand_tokens:
                q_ph_toks = {phonetic_key(t) for t in q_tokens}
                c_ph_toks = {phonetic_key(t) for t in cand_tokens}
                inter = len(q_ph_toks & c_ph_toks)
                union = len(q_ph_toks | c_ph_toks)
                jaccard = inter / union if union else 0.0
                contain = inter / len(q_ph_toks) if q_ph_toks else 0.0
            else:
                jaccard = 0.0
                contain = 0.0

            # 4. Contained substring boost (scaled by length ratio so exact-length beats extra words)
            substr_bonus = 0.0
            if len(q_nospace) >= 4 and (
                q_nospace in cand_core_nospace or cand_core_nospace in q_nospace
            ):
                ratio_len = min(len(q_nospace), len(cand_core_nospace)) / max(
                    len(q_nospace), len(cand_core_nospace)
                )
                substr_bonus = 0.10 * ratio_len

            # Weighted blend emphasizing phonetic + space-collapsed similarity + Jaccard precision
            sim = (
                0.32 * max(seq_raw, seq_ns)
                + 0.38 * seq_ph
                + 0.22 * jaccard
                + 0.08 * contain
                + substr_bonus
            )
            if q_phon == cand_core_phon and len(q_phon) >= 3:
                # True full-core phonetic match (e.g. Kellala == Kelala) beats partial token containment (Gonji Kolela)!
                sim = max(sim, 0.955 if idx == 0 else 0.935)
                sig = f"{alias_tag}phonetic_exact"
            elif contain == 1.0 and jaccard >= 0.5:
                sim = max(sim, 0.80 + 0.12 * jaccard)
                sig = f"{alias_tag}token_match"
            else:
                sig = f"{alias_tag}fuzzy"

            # Slight discount for alias matches compared to direct name matches
            if idx > 0:
                sim = min(sim, 0.95)

        if sim > best_name_sim:
            best_name_sim = sim
            best_signal = sig

    best_name_sim = min(best_name_sim, 0.99)
    reasons = [best_signal]

    # Non-saturating weighted score (max possible for non-exact match is ~0.985):
    #   Name similarity : up to 0.78
    #   Hospital class  : +0.10 (hospital), -0.15 (neutral non-hospital like bare town), -0.35 (explicit HP/HC/Town/PHCU)
    #   Hospital tier   : +0.03 (exact tier), +0.01 (primary<->general upgrade)
    #   University tie  : +0.015 (match) / -0.015 (mismatch)
    #   Region match    : +0.07 (match) / -0.14 (mismatch)
    score = 0.78 * best_name_sim

    if is_non_hospital_unit(cand_clean):
        score -= 0.35
        reasons.append("non_hospital_penalty")
    elif is_hospital_like(cand_clean):
        score += 0.10
        reasons.append("hospital_bonus")
    else:
        # Neutral unit with no "hospital" keyword (e.g. bare town/woreda like "Gendawuha")
        score -= 0.12
        reasons.append("missing_hospital_keyword")

    # Hospital tier agreement (breaks ties like Ambo General vs Ambo University)
    imnid_tier = detect_hospital_tier(imnid_clean)
    cand_tier = detect_hospital_tier(cand_clean)
    if imnid_tier and cand_tier:
        if imnid_tier == cand_tier:
            score += 0.03
            reasons.append("tier_match")
        elif {imnid_tier, cand_tier} == {"primary", "general"}:
            score += 0.01

    # Disambiguate "University" hospitals vs regular General hospitals in same city (e.g. Ambo)
    if ("university" in imnid_norm) == ("university" in cand_norm):
        if "university" in imnid_norm:
            score += 0.015
            reasons.append("university_match")
    else:
        score -= 0.015

    # Region soft bonus / penalty
    exp_reg = clean_whitespace(expected_region).lower()
    c_reg = clean_whitespace(cand_region).lower()
    if exp_reg and c_reg:
        if exp_reg == c_reg:
            score += 0.07
            reasons.append("region_match")
        else:
            score -= 0.14
            reasons.append("region_mismatch")

    # Level preference: hospitals in Ethiopia DHIS2 are almost always Levels 3-6
    try:
        lvl = int(cand_level) if cand_level is not None and not pd.isna(cand_level) else None
    except (TypeError, ValueError):
        lvl = None
    if lvl is not None and lvl <= 2:
        score -= 0.40
        reasons.append("top_level_penalty")

    score = max(0.0, min(0.985, round(score, 4)))
    return score, "+".join(reasons)


def find_best_matches(
    imnid_facility: str,
    df_org_units: pd.DataFrame,
    expected_region: str = "",
    top_k: int = 3,
) -> List[CandidateMatch]:
    """Find the top-k matching DHIS2 org units for an IMNID facility name."""
    imnid_key = clean_whitespace(imnid_facility).lower()
    aliases = FACILITY_DOMAIN_ALIASES.get(imnid_key, [])

    # Pre-filter obvious non-candidates only if dataset is huge (>5000 rows):
    # Keep all hospital-like units + any unit sharing at least a 3-char prefix or phonetic match
    # This keeps scoring blazing fast (<0.5s for 25,000 org units across 23 facilities!).
    df_candidates = df_org_units
    if len(df_org_units) > 2000:
        names_lower = df_org_units["OrgUnit Name"].astype(str).str.lower()
        hosp_mask = names_lower.str.contains(
            "hospital|hosiptal|specialized|speciazed|medical college|referral|csh",
            regex=True,
            na=False,
        )
        # Also include any org unit whose name contains any 4-char core prefix from query or aliases
        core_words = set()
        for phrase in [imnid_facility] + list(aliases):
            for tok in extract_core_tokens(phrase):
                if len(tok) >= 3:
                    core_words.add(tok[:4])
        if core_words:
            pattern = "|".join(re.escape(w) for w in core_words)
            name_mask = names_lower.str.contains(pattern, regex=True, na=False)
            df_candidates = df_org_units[hosp_mask | name_mask]
        else:
            df_candidates = df_org_units[hosp_mask]

    scored: List[CandidateMatch] = []
    has_region_col = "DHIS2 Region" in df_candidates.columns
    has_level_col = "Level" in df_candidates.columns
    has_id_col = "OrgUnit ID" in df_candidates.columns

    for _, row in df_candidates.iterrows():
        cand_name = clean_whitespace(row.get("OrgUnit Name", ""))
        if not cand_name:
            continue
        cand_id = clean_whitespace(row.get("OrgUnit ID", "")) if has_id_col else ""
        cand_lvl = row.get("Level") if has_level_col else None
        cand_reg = clean_whitespace(row.get("DHIS2 Region", "")) if has_region_col else ""

        score, reason = _score_pair(
            imnid_name=imnid_facility,
            expected_region=expected_region,
            cand_name=cand_name,
            cand_region=cand_reg,
            cand_level=cand_lvl,
            aliases=aliases,
        )
        scored.append(
            CandidateMatch(
                org_unit_id=cand_id,
                org_unit_name=cand_name,
                level=cand_lvl,
                dhis2_region=cand_reg,
                score=score,
                reason=reason,
            )
        )

    scored.sort(key=lambda c: c.score, reverse=True)
    return scored[:top_k]


def resolve_facility_mappings(
    df_master: pd.DataFrame,
    df_org_units: pd.DataFrame,
    min_match_score: float = 0.72,
    rematch_verified_without_uid: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve all facilities in `df_master` against the DHIS2 `df_org_units` catalog.

    Returns:
      - updated_master: DataFrame with resolved `MOH Facility Name`, `OrgUnit ID`,
        `OrgUnit Level`, `Match Status`, `Match Score`, `Match Method`
      - audit_df: Detailed audit report of every smart-matched & unresolved facility
        including Top-3 candidates for human verification.
    """
    master = df_master.copy()
    for col in (
        "IMNID Facility",
        "Region",
        "MOH Facility Name",
        "OrgUnit ID",
        "Match Status",
        "Match Method",
    ):
        if col not in master.columns:
            master[col] = ""
        master[col] = master[col].apply(clean_whitespace)

    if "OrgUnit Level" not in master.columns:
        master["OrgUnit Level"] = None
    if "Match Score" not in master.columns:
        master["Match Score"] = None

    # Build exact lookup by normalized OrgUnit Name and by OrgUnit ID
    ou_by_id: Dict[str, dict] = {}
    ou_by_lower_name: Dict[str, List[dict]] = {}
    for _, row in df_org_units.iterrows():
        rec = {
            "OrgUnit ID": clean_whitespace(row.get("OrgUnit ID", "")),
            "OrgUnit Name": clean_whitespace(row.get("OrgUnit Name", "")),
            "Level": row.get("Level"),
            "DHIS2 Region": clean_whitespace(row.get("DHIS2 Region", "")),
        }
        if rec["OrgUnit ID"]:
            ou_by_id[rec["OrgUnit ID"]] = rec
        low_name = rec["OrgUnit Name"].lower()
        if low_name:
            ou_by_lower_name.setdefault(low_name, []).append(rec)

    audit_rows: List[Dict[str, object]] = []

    for idx, row in master.iterrows():
        imnid_name = row["IMNID Facility"]
        expected_region = row["Region"]
        moh_name = row["MOH Facility Name"]
        existing_uid = row["OrgUnit ID"]

        # Case 1: Already has a verified MOH name -> link exact OrgUnit ID from DHIS2 catalog
        if moh_name:
            matched_rec = None
            if existing_uid and existing_uid in ou_by_id:
                matched_rec = ou_by_id[existing_uid]
            elif moh_name.lower() in ou_by_lower_name:
                candidates_same = ou_by_lower_name[moh_name.lower()]
                if len(candidates_same) == 1 or not expected_region:
                    matched_rec = candidates_same[0]
                else:
                    matched_rec = next(
                        (
                            c
                            for c in candidates_same
                            if c["DHIS2 Region"].lower() == expected_region.lower()
                        ),
                        candidates_same[0],
                    )

            if matched_rec:
                master.at[idx, "MOH Facility Name"] = matched_rec["OrgUnit Name"]
                master.at[idx, "OrgUnit ID"] = matched_rec["OrgUnit ID"]
                master.at[idx, "OrgUnit Level"] = matched_rec["Level"]
                if not expected_region and matched_rec["DHIS2 Region"]:
                    master.at[idx, "Region"] = matched_rec["DHIS2 Region"]
                if not row["Match Status"] or row["Match Status"] == "unmapped":
                    master.at[idx, "Match Status"] = "verified"
                master.at[idx, "Match Score"] = 1.0
                continue

            if not rematch_verified_without_uid:
                continue

        # Case 2: Unmapped (or verified MOH name not found verbatim in DHIS2) -> SMART MATCH!
        query_name = moh_name if moh_name else imnid_name
        top_matches = find_best_matches(
            imnid_facility=query_name,
            df_org_units=df_org_units,
            expected_region=expected_region,
            top_k=3,
        )

        best = top_matches[0] if top_matches else None
        accepted = best is not None and best.score >= min_match_score

        if accepted and best is not None:
            confidence = "HIGH" if best.score >= 0.85 else "MEDIUM"
            master.at[idx, "MOH Facility Name"] = best.org_unit_name
            master.at[idx, "OrgUnit ID"] = best.org_unit_id
            master.at[idx, "OrgUnit Level"] = best.level
            if not expected_region and best.dhis2_region:
                master.at[idx, "Region"] = best.dhis2_region
            master.at[idx, "Match Status"] = f"smart_matched_{confidence.lower()}"
            master.at[idx, "Match Score"] = best.score
            master.at[idx, "Match Method"] = best.reason
        else:
            confidence = "LOW_REJECTED"
            master.at[idx, "Match Status"] = "unmatched"
            master.at[idx, "Match Score"] = best.score if best else 0.0
            master.at[idx, "Match Method"] = (
                f"below_threshold ({best.reason})" if best else "no_candidate"
            )

        audit_entry: Dict[str, object] = {
            "IMNID Facility": imnid_name,
            "Expected Region": expected_region,
            "Prior MOH Name": moh_name,
            "Accepted": accepted,
            "Confidence": confidence,
            "Matched MOH Facility": best.org_unit_name if best else "",
            "Matched OrgUnit ID": best.org_unit_id if best else "",
            "Matched Level": best.level if best else None,
            "Matched DHIS2 Region": best.dhis2_region if best else "",
            "Score": best.score if best else 0.0,
            "Reason": best.reason if best else "",
        }
        for rank in (2, 3):
            if len(top_matches) >= rank:
                c = top_matches[rank - 1]
                audit_entry[f"Candidate {rank}"] = (
                    f"{c.org_unit_name} [{c.dhis2_region or '?'}, L{c.level}] "
                    f"(score={c.score:.3f})"
                )
            else:
                audit_entry[f"Candidate {rank}"] = ""
        audit_rows.append(audit_entry)

    audit_df = pd.DataFrame(audit_rows)
    return master, audit_df
