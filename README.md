# IMNID Maternal & Newborn Aggregated Data Generator

Self-contained tool to fetch, map, impute, and export finalized monthly **Maternal (Total Births — `lzhOxCHJMOV`)** and **Newborn (NICU Admissions — `wYCdkaukhi6`)** Excel files from Ethiopia MOH DHIS2.

## Generated Files (`outputs/latest/`)
- **`aggregated_admission_mothers.xlsx`** (`Sheet1`: `region_name`, `org_unit_name`, `<YYYYMM...>`, `source`)
- **`aggregated_admission_newborn.xlsx`** (`Sheet1`: `region_name`, `org_unit_name`, `<YYYYMM...>`, `source`)

### Built-in Data Rules
- **124 IMNID Facilities**: Pre-mapped with DHIS2 `OrgUnit ID`s, Regions, and canonical `EMR` / `DHIS` `source` values in [config/facility_master_mapping.json](config/facility_master_mapping.json) (with automatic smart-matching for any newly added hospitals).
- **Empty vs. Zero Imputation**: Explicitly reported `0`s stay `0`; empty (`NaN`) cells after reported months are populated with the average of all prior months and **highlighted in amber (`#FFF2CC`)** with an Excel hover comment showing the exact calculation.

---

## Setup for Team Members

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Add Your DHIS2 Credentials
Copy `.env.example` to `.env` and fill in your credentials (`.env` is git-ignored):
```env
DHIS2_URL=https://dhis.moh.gov.et
DHIS2_USERNAME=your_username
DHIS2_PASSWORD=your_password
```

### 3. Run via Web Interface (Recommended)
Double-click **`start_app.bat`** or run:
```powershell
python app.py
```
Your browser opens automatically to **`http://127.0.0.1:8050`** (or the next free port). Click **Fetch & Generate Both Files**, preview the amber-highlighted cells, and download both finalized Excel workbooks.

### 4. Or Run via Command Line
```powershell
python run_pipeline.py
```
Optional flags: `--start-period 201707`, `--end-period 201903`, `--round-decimals 0`, `--refresh-org-units`, `--maternal-input <file>`, `--newborn-input <file>`.

---

## Run Tests
```powershell
python tests/test_pipeline.py
```
