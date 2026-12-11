"""DHIS2 web-session client, org-unit catalog fetcher, and fast analytics fetcher."""

from __future__ import annotations

import re
import time
from io import StringIO
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd
import requests

from .config import (
    CACHE_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_DHIS2_URL,
    ORG_UNITS_CACHE_FILE,
    normalize_region_name,
)


class DHIS2Client:
    """Client for Ethiopia MOH DHIS2 using web form login (CSRF-aware) + REST API."""

    def __init__(
        self,
        base_url: str = DEFAULT_DHIS2_URL,
        username: str = "",
        password: str = "",
        timeout: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.username = username
        self.password = password
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.5",
                "Connection": "keep-alive",
            }
        )
        self.logged_in = False
        self.user_name: Optional[str] = None

    def login(self) -> str:
        """Authenticate via DHIS2 web login (extracting CSRF token when present)."""
        if not self.username or not self.password:
            raise ValueError(
                "DHIS2 credentials are missing. Set DHIS2_USERNAME and DHIS2_PASSWORD "
                "in .env or pass --username / --password."
            )

        login_url = f"{self.base_url}/dhis-web-commons-security/login.action"
        csrf_token = None

        try:
            page_resp = self.session.get(login_url, timeout=self.timeout)
            page_resp.raise_for_status()
            match = re.search(
                r'name=["\']csrfToken["\']\s+value=["\']([^"\']+)["\']',
                page_resp.text,
            )
            if match:
                csrf_token = match.group(1)
        except requests.RequestException as exc:
            print(f"  [warn] Could not pre-fetch login page for CSRF token: {exc}")

        payload = {
            "j_username": self.username,
            "j_password": self.password,
        }
        if csrf_token:
            payload["csrfToken"] = csrf_token

        self.session.headers.update(
            {
                "Referer": login_url,
                "Origin": self.base_url,
                "Content-Type": "application/x-www-form-urlencoded",
            }
        )

        self.session.post(
            login_url, data=payload, allow_redirects=True, timeout=self.timeout
        )

        # Verify session via /api/me
        verify_resp = self.session.get(
            f"{self.base_url}/api/me.json",
            params={"fields": "id,name,displayName,username"},
            timeout=self.timeout,
        )
        if verify_resp.status_code != 200:
            raise RuntimeError(
                f"DHIS2 session verification failed (HTTP {verify_resp.status_code}). "
                "Check username, password, and DHIS2 URL."
            )

        info = verify_resp.json()
        self.logged_in = True
        self.user_name = info.get("displayName") or info.get("name") or self.username
        print(f"[OK] Authenticated to {self.base_url} as: {self.user_name}")
        return self.user_name

    def _get_with_retry(
        self,
        url: str,
        params=None,
        max_retries: int = 4,
        backoff_base: float = 1.5,
    ) -> requests.Response:
        """GET with automatic retry + fresh TLS connection on transient SSL/network errors."""
        last_exc: Optional[Exception] = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                if resp.status_code in (502, 503, 504) and attempt < max_retries:
                    wait = backoff_base * attempt
                    print(
                        f"  [retry {attempt}/{max_retries}] HTTP {resp.status_code}; retrying in {wait:.1f}s..."
                    )
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp
            except (
                requests.exceptions.SSLError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError,
            ) as exc:
                last_exc = exc
                # Drop potentially corrupted keep-alive TLS sockets before retrying
                for adapter in self.session.adapters.values():
                    pool = getattr(adapter, "poolmanager", None)
                    if pool is not None:
                        pool.clear()
                if attempt < max_retries:
                    wait = backoff_base * attempt
                    print(
                        f"  [retry {attempt}/{max_retries}] Transient network/SSL error ({type(exc).__name__}); "
                        f"opening fresh connection in {wait:.1f}s..."
                    )
                    time.sleep(wait)
                else:
                    raise
        assert last_exc is not None
        raise last_exc

    def fetch_all_org_units(
        self,
        cache_path: Optional[Path] = ORG_UNITS_CACHE_FILE,
        use_cache: bool = True,
        page_size: int = 500,
    ) -> pd.DataFrame:
        """Fetch all organisation units across all levels, deriving Level-2 Region names.

        Caches the result to `cache_path` so repeated monthly runs don't re-download
        25,000+ org units unless `--refresh-org-units` is passed.
        """
        if use_cache and cache_path and cache_path.exists():
            print(f"[cache] Loading DHIS2 org units from {cache_path}")
            df_cached = pd.read_excel(cache_path)
            if not df_cached.empty and "OrgUnit ID" in df_cached.columns:
                print(f"[cache] Loaded {len(df_cached):,} cached org units.")
                return df_cached

        if not self.logged_in:
            self.login()

        print("[DHIS2] Fetching organisation units across all levels...")
        rows: List[Dict[str, object]] = []
        page = 1

        while True:
            resp = self._get_with_retry(
                f"{self.base_url}/api/organisationUnits.json",
                params={
                    "fields": "id,displayName,level,path,parent[id,displayName]",
                    "paging": "true",
                    "page": page,
                    "pageSize": page_size,
                    "order": "level:asc",
                },
            )
            payload = resp.json()
            org_units = payload.get("organisationUnits", [])
            if not org_units:
                break

            for ou in org_units:
                parent = ou.get("parent") or {}
                rows.append(
                    {
                        "OrgUnit ID": ou.get("id", ""),
                        "OrgUnit Name": (ou.get("displayName") or "").strip(),
                        "Level": ou.get("level"),
                        "Parent ID": parent.get("id", ""),
                        "Parent Name": (parent.get("displayName") or "").strip(),
                        "Path": ou.get("path", ""),
                    }
                )

            pager = payload.get("pager") or {}
            page_count = pager.get("pageCount", 1)
            print(
                f"  Page {page}/{page_count}: {len(org_units)} org units "
                f"(total: {len(rows):,})"
            )
            if page >= page_count:
                break
            page += 1
            time.sleep(0.25)

        if not rows:
            raise RuntimeError("No organisation units returned from DHIS2.")

        df = pd.DataFrame(rows)
        df = enrich_org_units_with_hierarchy(df)

        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_excel(cache_path, index=False)
            print(f"[cache] Saved {len(df):,} org units to {cache_path}")

        return df

    def fetch_analytics(
        self,
        data_element_uids: Sequence[str],
        periods: Sequence[str],
        org_unit_ids: Sequence[str],
        org_unit_lookup: Optional[Dict[str, Dict[str, object]]] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> pd.DataFrame:
        """Fetch DHIS2 analytics CSV for one or more data elements in fast batches.

        Because we pass ONLY the resolved IMNID facility OrgUnit IDs (~124 facilities)
        rather than all 25,000+ DHIS2 org units, BOTH Maternal and Newborn analytics
        finish in 1-2 API calls instead of 100+ calls!
        """
        if not self.logged_in:
            self.login()

        if not org_unit_ids:
            raise ValueError("org_unit_ids cannot be empty.")

        dx_param = ";".join(data_element_uids)
        pe_param = ";".join(str(p) for p in periods)
        unique_ous = list(dict.fromkeys(uid for uid in org_unit_ids if uid))

        analytics_url = f"{self.base_url}/api/analytics.csv"
        dfs: List[pd.DataFrame] = []
        total_batches = (len(unique_ous) + batch_size - 1) // batch_size

        print(
            f"[DHIS2] Fetching analytics for {len(data_element_uids)} data element(s), "
            f"{len(periods)} period(s), {len(unique_ous)} org unit(s) "
            f"in {total_batches} batch(es)..."
        )

        for idx in range(0, len(unique_ous), batch_size):
            batch = unique_ous[idx : idx + batch_size]
            batch_no = idx // batch_size + 1
            ou_param = ";".join(batch)

            params = [
                ("dimension", f"dx:{dx_param}"),
                ("dimension", f"pe:{pe_param}"),
                ("dimension", f"ou:{ou_param}"),
                ("displayProperty", "NAME"),
            ]
            query_string = "&".join(f"{k}={v}" for k, v in params)
            url = f"{analytics_url}?{query_string}"

            resp = self._get_with_retry(url)

            content_type = resp.headers.get("Content-Type", "")
            if "text/html" in content_type.lower():
                raise RuntimeError(
                    "DHIS2 returned HTML instead of CSV (session may have expired)."
                )

            text = resp.text.strip()
            if not text:
                print(f"  Batch {batch_no}/{total_batches}: empty response")
                continue

            df_batch = pd.read_csv(StringIO(text))
            if not df_batch.empty:
                dfs.append(df_batch)
                print(f"  Batch {batch_no}/{total_batches}: {len(df_batch):,} rows")
            else:
                print(f"  Batch {batch_no}/{total_batches}: 0 rows")

            if batch_no < total_batches:
                time.sleep(0.5)

        if not dfs:
            return pd.DataFrame(
                columns=[
                    "Data",
                    "Period",
                    "Organisation unit",
                    "Organisation Unit Name",
                    "Org Unit Level",
                    "DHIS2 Region",
                    "Value",
                ]
            )

        df_all = pd.concat(dfs, ignore_index=True).drop_duplicates()

        # Standardize column names from analytics.csv
        col_rename = {}
        for col in df_all.columns:
            low = col.strip().lower()
            if low in ("data", "dx", "data element"):
                col_rename[col] = "Data"
            elif low in ("period", "pe"):
                col_rename[col] = "Period"
            elif low in ("organisation unit", "organization unit", "ou", "orgunit"):
                col_rename[col] = "Organisation unit"
            elif low in ("value", "val"):
                col_rename[col] = "Value"
        df_all = df_all.rename(columns=col_rename)

        if "Value" in df_all.columns:
            df_all["Value"] = pd.to_numeric(df_all["Value"], errors="coerce")

        # Attach OrgUnit Name, Level, and DHIS2 Region from lookup
        if org_unit_lookup and "Organisation unit" in df_all.columns:
            df_all["Organisation Unit Name"] = df_all["Organisation unit"].map(
                lambda uid: (org_unit_lookup.get(uid) or {}).get("OrgUnit Name", "")
            )
            df_all["Org Unit Level"] = df_all["Organisation unit"].map(
                lambda uid: (org_unit_lookup.get(uid) or {}).get("Level", None)
            )
            df_all["DHIS2 Region"] = df_all["Organisation unit"].map(
                lambda uid: (org_unit_lookup.get(uid) or {}).get("DHIS2 Region", "")
            )

        return df_all


def enrich_org_units_with_hierarchy(df_org_units: pd.DataFrame) -> pd.DataFrame:
    """Add DHIS2 Region ID and normalized DHIS2 Region Name using Level-2 path segments."""
    df = df_org_units.copy()
    id_to_name = dict(
        zip(df["OrgUnit ID"].astype(str), df["OrgUnit Name"].astype(str))
    )

    def _extract_region_id(path_val: object) -> str:
        if not isinstance(path_val, str):
            return ""
        parts = [p for p in path_val.strip("/").split("/") if p]
        # Level 1 = National (Ethiopia), Level 2 = Region
        return parts[1] if len(parts) >= 2 else ""

    def _extract_zone_id(path_val: object) -> str:
        if not isinstance(path_val, str):
            return ""
        parts = [p for p in path_val.strip("/").split("/") if p]
        return parts[2] if len(parts) >= 3 else ""

    df["Region ID"] = df["Path"].apply(_extract_region_id)
    df["DHIS2 Region Raw"] = df["Region ID"].map(id_to_name).fillna("")
    df["DHIS2 Region"] = df["DHIS2 Region Raw"].apply(
        lambda r: normalize_region_name(r) or ""
    )
    df["Zone ID"] = df["Path"].apply(_extract_zone_id)
    df["DHIS2 Zone"] = df["Zone ID"].map(id_to_name).fillna("")
    return df


def build_org_unit_lookup(df_org_units: pd.DataFrame) -> Dict[str, Dict[str, object]]:
    """Create a fast dict lookup keyed by OrgUnit ID."""
    lookup: Dict[str, Dict[str, object]] = {}
    for _, row in df_org_units.iterrows():
        uid = str(row.get("OrgUnit ID", "")).strip()
        if not uid:
            continue
        lookup[uid] = {
            "OrgUnit Name": str(row.get("OrgUnit Name", "")).strip(),
            "Level": row.get("Level"),
            "DHIS2 Region": str(row.get("DHIS2 Region", "")).strip(),
            "DHIS2 Zone": str(row.get("DHIS2 Zone", "")).strip(),
            "Parent Name": str(row.get("Parent Name", "")).strip(),
        }
    return lookup
