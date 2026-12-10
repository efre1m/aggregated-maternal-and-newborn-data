"""Simple Single-Interface Web App for generating finalized IMNID Excel files:
  - aggregated_admission_mothers.xlsx
  - aggregated_admission_newborn.xlsx
"""

from __future__ import annotations

import datetime as dt
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.config import (
    CACHE_DIR,
    DEFAULT_DHIS2_PASSWORD,
    DEFAULT_DHIS2_URL,
    DEFAULT_DHIS2_USERNAME,
    DEFAULT_START_PERIOD,
    LATEST_DIR,
    current_ethiopian_period,
)
from src.tracker import OUTPUT_FILENAMES
from src.transformer import detect_period_columns

WEB_DIR = BASE_DIR / "web"
UPLOAD_DIR = CACHE_DIR / "uploads"

app = FastAPI(title="IMNID Aggregated Data Generator", version="2.0.0")


class JobState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status = "idle"  # idle | running | completed | failed
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.logs: List[str] = []

    def start(self, cmd: List[str], env_overrides: Dict[str, str]) -> None:
        with self._lock:
            if self.status == "running":
                raise HTTPException(status_code=409, detail="Generation is already running.")
            self.status = "running"
            self.started_at = time.time()
            self.finished_at = None
            self.logs = [f"[{dt.datetime.now().strftime('%H:%M:%S')}] Starting pipeline..."]

        threading.Thread(
            target=self._worker, args=(cmd, env_overrides), daemon=True
        ).start()

    def _worker(self, cmd: List[str], env_overrides: Dict[str, str]) -> None:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        env.update(env_overrides)
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                with self._lock:
                    self.logs.append(line.rstrip("\r\n"))
            rc = proc.wait()
            with self._lock:
                self.finished_at = time.time()
                self.status = "completed" if rc == 0 else "failed"
                self.logs.append(
                    "Completed successfully." if rc == 0 else f"Failed (exit code {rc})."
                )
        except Exception as exc:
            with self._lock:
                self.finished_at = time.time()
                self.status = "failed"
                self.logs.append(f"Error: {exc}")

    def snapshot(self) -> dict:
        with self._lock:
            elapsed = None
            if self.started_at is not None:
                end = self.finished_at if self.finished_at is not None else time.time()
                elapsed = round(end - self.started_at, 1)
            return {
                "status": self.status,
                "elapsed_seconds": elapsed,
                "logs": list(self.logs[-120:]),
            }


job = JobState()


class GenerateRequest(BaseModel):
    start_period: str = DEFAULT_START_PERIOD
    end_period: Optional[str] = None
    round_decimals: int = 2
    refresh_org_units: bool = False
    username: Optional[str] = None
    password: Optional[str] = None


def _clean_val(v):
    if pd.isna(v):
        return None
    return v.item() if hasattr(v, "item") else v


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse((WEB_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/status")
def status():
    has_creds = bool(
        (os.getenv("DHIS2_USERNAME") or DEFAULT_DHIS2_USERNAME)
        and (os.getenv("DHIS2_PASSWORD") or DEFAULT_DHIS2_PASSWORD)
    )
    files = {}
    for key, fname in OUTPUT_FILENAMES.items():
        fpath = LATEST_DIR / fname
        if fpath.exists():
            stat = fpath.stat()
            files[key] = {
                "filename": fname,
                "updated_at": dt.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
            }
    return {
        "dhis2_url": os.getenv("DHIS2_URL") or DEFAULT_DHIS2_URL,
        "has_env_credentials": has_creds,
        "default_start_period": DEFAULT_START_PERIOD,
        "current_ethiopian_period": current_ethiopian_period(),
        "files": files,
        "job": job.snapshot(),
    }


@app.get("/api/job")
def get_job():
    return job.snapshot()


@app.post("/api/generate")
def generate_live(req: GenerateRequest):
    cmd = [
        sys.executable,
        str(BASE_DIR / "run_pipeline.py"),
        "--datasets",
        "maternal",
        "newborn",
        "--start-period",
        req.start_period.strip() or DEFAULT_START_PERIOD,
        "--round-decimals",
        str(req.round_decimals),
        "--save-smart-matches",
    ]
    if req.end_period and req.end_period.strip():
        cmd += ["--end-period", req.end_period.strip()]
    if req.refresh_org_units:
        cmd.append("--refresh-org-units")

    env_overrides: Dict[str, str] = {}
    if req.username and req.username.strip():
        env_overrides["DHIS2_USERNAME"] = req.username.strip()
    if req.password and req.password.strip():
        env_overrides["DHIS2_PASSWORD"] = req.password.strip()

    job.start(cmd, env_overrides)
    return {"started": True, "job": job.snapshot()}


@app.post("/api/generate-offline")
async def generate_offline(
    maternal_file: Optional[UploadFile] = File(default=None),
    newborn_file: Optional[UploadFile] = File(default=None),
    round_decimals: int = Form(default=2),
):
    if maternal_file is None and newborn_file is None:
        raise HTTPException(status_code=400, detail="Select a Maternal and/or Newborn file.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    cmd = [
        sys.executable,
        str(BASE_DIR / "run_pipeline.py"),
        "--round-decimals",
        str(round_decimals),
    ]
    datasets = []

    if maternal_file and maternal_file.filename:
        dest = UPLOAD_DIR / f"{ts}_maternal{Path(maternal_file.filename).suffix or '.xlsx'}"
        dest.write_bytes(await maternal_file.read())
        cmd += ["--maternal-input", str(dest)]
        datasets.append("maternal")

    if newborn_file and newborn_file.filename:
        dest = UPLOAD_DIR / f"{ts}_newborn{Path(newborn_file.filename).suffix or '.xlsx'}"
        dest.write_bytes(await newborn_file.read())
        cmd += ["--newborn-input", str(dest)]
        datasets.append("newborn")

    cmd += ["--datasets", *datasets]
    job.start(cmd, {})
    return {"started": True, "job": job.snapshot()}


@app.get("/api/preview/{dataset_key}")
def preview_dataset(dataset_key: str):
    if dataset_key not in OUTPUT_FILENAMES:
        raise HTTPException(status_code=400, detail="Use 'maternal' or 'newborn'.")

    fname = OUTPUT_FILENAMES[dataset_key]
    excel_path = LATEST_DIR / fname
    if not excel_path.exists():
        return {"available": False, "filename": fname}

    df = pd.read_excel(excel_path, sheet_name="Sheet1")
    df.columns = [str(c).strip() for c in df.columns]
    period_cols = detect_period_columns(df.columns)

    imputed_cells: Dict[str, dict] = {}
    audit_path = LATEST_DIR / f"{dataset_key}_imputation_audit.csv"
    if audit_path.exists():
        df_audit = pd.read_csv(audit_path)
        if not df_audit.empty and "Status" in df_audit.columns:
            for _, r in df_audit[df_audit["Status"] == "imputed"].iterrows():
                fac = str(r.get("IMNID Facility", "")).strip()
                per = str(r.get("Period", "")).strip()
                if per.endswith(".0"):
                    per = per[:-2]
                imputed_cells[f"{fac}||{per}"] = {
                    "prior_months": _clean_val(r.get("Prior Non-Empty Months")),
                    "prior_sum": _clean_val(r.get("Prior Sum")),
                    "value": _clean_val(r.get("Imputed Value")),
                }

    rows = [{c: _clean_val(r[c]) for c in df.columns} for _, r in df.iterrows()]
    return {
        "available": True,
        "filename": fname,
        "columns": df.columns.tolist(),
        "period_cols": period_cols,
        "rows": rows,
        "imputed_cells": imputed_cells,
        "imputed_count": len(imputed_cells),
        "facility_count": len(rows),
    }


@app.get("/api/download/{dataset_key}")
def download_final(dataset_key: str):
    if dataset_key not in OUTPUT_FILENAMES:
        raise HTTPException(status_code=400, detail="Use 'maternal' or 'newborn'.")
    fname = OUTPUT_FILENAMES[dataset_key]
    fpath = LATEST_DIR / fname
    if not fpath.exists():
        raise HTTPException(status_code=404, detail=f"{fname} not generated yet.")
    return FileResponse(path=fpath, filename=fname)


def _find_free_port(host: str, preferred_port: int, max_tries: int = 20) -> int:
    for port in range(preferred_port, preferred_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred_port


def main() -> None:
    host = "127.0.0.1"
    preferred = int(os.getenv("IMNID_APP_PORT", "8050"))
    port = _find_free_port(host, preferred)
    if port != preferred:
        print(f"Port {preferred} is already in use; starting on free port {port} instead.")
    url = f"http://{host}:{port}"
    print(f"IMNID Aggregated Data Generator running at {url} (Ctrl+C to stop)")
    if os.getenv("IMNID_NO_BROWSER") != "1":
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
