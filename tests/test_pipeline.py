"""Comprehensive unit and integration tests for the unified IMNID pipeline."""

from __future__ import annotations

import datetime as dt
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import (
    MASTER_MAPPING_FILE,
    current_ethiopian_period,
    generate_monthly_periods,
    gregorian_to_ethiopian,
    load_master_mapping,
)
from src.imputer import impute_empty_with_prior_average
from src.smart_mapper import find_best_matches, resolve_facility_mappings
from src.source_tagger import add_source_column_to_dataframe
from src.transformer import map_facilities_and_regions, pivot_long_to_wide


class TestEthiopianCalendar(unittest.TestCase):
    def test_known_anchor_dates(self):
        # March 15, 2025 -> Megabit 2017 EC (201707)
        self.assertEqual(current_ethiopian_period(dt.date(2025, 3, 15)), "201707")
        # November 12, 2026 -> Hidar 2019 EC (201903)
        self.assertEqual(current_ethiopian_period(dt.date(2026, 11, 12)), "201903")
        # Pagume (Sept 8, 2025 = 13th month of 2017 EC) clamps to 201712
        y, m, _ = gregorian_to_ethiopian(dt.date(2025, 9, 8))
        self.assertEqual((y, m), (2017, 13))
        self.assertEqual(current_ethiopian_period(dt.date(2025, 9, 8)), "201712")

    def test_generate_monthly_periods(self):
        periods = generate_monthly_periods("201707", "201902")
        self.assertEqual(len(periods), 20)
        self.assertEqual(periods[0], "201707")
        self.assertEqual(periods[5], "201712")
        self.assertEqual(periods[6], "201801")
        self.assertEqual(periods[-1], "201902")


class TestImputation(unittest.TestCase):
    def test_zero_stays_zero_and_empty_uses_prior_8_months_average(self):
        periods = [
            "201707", "201708", "201709", "201710",
            "201711", "201712", "201801", "201802",
            "201803", "201804",
        ]
        # 8 prior months before 201803: [100, 120, 0, 80, 100, 110, 90, 120] -> sum=720, avg=90.0
        # 201709 is explicit 0 -> MUST remain 0!
        # 201803 is empty -> MUST become 720 / 8 = 90.0
        # 201804 is empty -> 9 prior months sum = 720 + 90 = 810, avg = 90.0
        df = pd.DataFrame(
            [
                {
                    "Region": "Amhara",
                    "IMNID Facility": "Test Hospital",
                    "MOH Facility Name": "Test Hospital",
                    "201707": 100,
                    "201708": 120,
                    "201709": 0,
                    "201710": 80,
                    "201711": 100,
                    "201712": 110,
                    "201801": 90,
                    "201802": 120,
                    "201803": np.nan,
                    "201804": np.nan,
                }
            ]
        )

        df_imp, audit = impute_empty_with_prior_average(df, periods, round_decimals=2)
        self.assertEqual(df_imp.at[0, "201709"], 0.0)
        self.assertEqual(df_imp.at[0, "201803"], 90.0)
        self.assertEqual(df_imp.at[0, "201804"], 90.0)
        self.assertEqual(len(audit), 2)
        self.assertTrue((audit["Status"] == "imputed").all())
        self.assertEqual(audit.iloc[0]["Prior Non-Empty Months"], 8)
        self.assertEqual(audit.iloc[0]["Prior Sum"], 720.0)

    def test_leading_empty_and_middle_gap(self):
        periods = ["201707", "201708", "201709", "201710"]
        df = pd.DataFrame(
            [
                {
                    "Region": "Oromia",
                    "IMNID Facility": "Leading Blank Hosp",
                    "MOH Facility Name": "Leading Blank Hosp",
                    "201707": np.nan,
                    "201708": 100,
                    "201709": 200,
                    "201710": np.nan,
                }
            ]
        )
        # Mode 1: prior_non_empty -> 201707 stays NaN; 201710 = (100+200)/2 = 150
        df_imp1, audit1 = impute_empty_with_prior_average(
            df, periods, denominator_mode="prior_non_empty", round_decimals=2
        )
        self.assertTrue(pd.isna(df_imp1.at[0, "201707"]))
        self.assertEqual(df_imp1.at[0, "201710"], 150.0)
        self.assertEqual(audit1.iloc[0]["Status"], "skipped_first_period")
        self.assertEqual(audit1.iloc[1]["Status"], "imputed")

        # Mode 2: all_prior_columns -> 201710 has 3 calendar months before it -> (0+100+200)/3 = 100
        df_imp2, _ = impute_empty_with_prior_average(
            df, periods, denominator_mode="all_prior_columns", round_decimals=2
        )
        self.assertEqual(df_imp2.at[0, "201710"], 100.0)

    def test_pivot_preserves_zero_vs_nan(self):
        df_long = pd.DataFrame(
            [
                {"Organisation unit": "u1", "Organisation Unit Name": "Hosp A", "Org Unit Level": 4, "Period": "201707", "Value": 50},
                {"Organisation unit": "u1", "Organisation Unit Name": "Hosp A", "Org Unit Level": 4, "Period": "201708", "Value": 0},
                # 201709 intentionally omitted (not reported in DHIS2 -> must be NaN, NOT 0!)
                {"Organisation unit": "u2", "Organisation Unit Name": "Hosp B", "Org Unit Level": 4, "Period": "201709", "Value": 30},
            ]
        )
        wide, pcols = pivot_long_to_wide(df_long)
        self.assertEqual(len(wide), 2)  # Must NOT create Cartesian product across OrgUnit x Name x Level
        self.assertEqual(pcols, ["201707", "201708", "201709"])
        row_a = wide[wide["OrgUnit ID"] == "u1"].iloc[0]
        self.assertEqual(row_a["201707"], 50.0)
        self.assertEqual(row_a["201708"], 0.0)
        self.assertTrue(pd.isna(row_a["201709"]))


class TestSmartMapper(unittest.TestCase):
    def test_all_23_unidentified_facilities_against_realistic_dhis2_catalog(self):
        """Verify 23/23 smart mapping accuracy against realistic Ethiopia MOH DHIS2 names + decoys."""
        realistic_dhis2_rows = [
            # Expected true DHIS2 hospital targets (with realistic Ethiopia MOH spelling quirks)
            ("ID01", "Bedele General Hospital", 4, "Oromia"),
            ("ID02", "Chancho General Hospital", 4, "Oromia"),
            ("ID03", "Muke Turi Primary Hospital", 5, "Oromia"),
            ("ID04", "Sendafa Primary Hospital", 5, "Oromia"),
            ("ID05", "Setema Primary Hospital", 5, "Oromia"),
            ("ID06", "Adet Primary Hospital", 4, "Amhara"),
            ("ID07", "Andabet Primary Hospital", 4, "Amhara"),
            ("ID08", "Bichena Primary Hospital", 4, "Amhara"),
            ("ID09", "Debark General Hospital", 4, "Amhara"),
            ("ID10", "Debre Work Primary Hospital", 4, "Amhara"),
            ("ID11", "Koladiba Primary Hospital", 4, "Amhara"),  # Dembia town name in DHIS2!
            ("ID12", "Kelala Primary Hospital", 4, "Amhara"),
            ("ID13", "Kemise General Hospital", 4, "Amhara"),
            ("ID14", "Liben Primary Hospital", 4, "Amhara"),
            ("ID15", "Mekane Eyesus Primary Hospital", 4, "Amhara"),
            ("ID16", "Mertule Mariam Primary Hospital", 4, "Amhara"),
            ("ID17", "Metema Primary Hospital", 4, "Amhara"),
            ("ID18", "Nefas Mewcha Primary Hospital", 4, "Amhara"),
            ("ID19", "Etege Zewditu Primary Hospital", 4, "Amhara"),
            ("ID20", "Motta General Hospital", 4, "Amhara"),
            ("ID21", "Shewa Robit Primary Hospital", 4, "Amhara"),
            ("ID22", "University of Gondar Comprehensive Specialized Hospital", 4, "Amhara"),
            ("ID23", "Wegera Primary Hospital", 4, "Amhara"),
            # Realistic decoys (Health Centers, Health Posts, PHCUs, wrong-region collisions!)
            ("DC01", "Adet Health Center", 5, "Amhara"),
            ("DC02", "Bichena Health Post", 6, "Amhara"),
            ("DC03", "Bedele Health Center", 5, "Oromia"),
            ("DC04", "Debark Woreda Health Office", 4, "Amhara"),
            ("DC05", "Liben Primary Hospital", 5, "Oromia"),  # Wrong region decoy!
            ("DC06", "Motta Primary Hospital_PHCU", 5, "Amhara"),
            ("DC07", "Sendafa Health Center", 5, "Oromia"),
            ("DC08", "Wogera Health Center", 5, "Amhara"),
            ("DC09", "Metema Health Post_Closed", 6, "Amhara"),
            ("DC10", "Zewditu Memorial Hospital", 4, "Addis Ababa"),  # Wrong region decoy!
        ]
        df_ou = pd.DataFrame(
            realistic_dhis2_rows,
            columns=["OrgUnit ID", "OrgUnit Name", "Level", "DHIS2 Region"],
        )

        expected_ids = {
            "Bedelle General Hospital": "ID01",
            "Chancho General Hospital": "ID02",
            "MukaTuri Primary Hospital": "ID03",
            "Sandafa Primary Hospital": "ID04",
            "Setema Primary Hospital": "ID05",
            "Adet Primary Hospital": "ID06",
            "Andabet Primary Hospital": "ID07",
            "Bichena Primary Hospital": "ID08",
            "Debark General Hospital": "ID09",
            "Debrwork Primary Hospital": "ID10",
            "Dembia Primary Hospital": "ID11",
            "Kellala Primary Hospital": "ID12",
            "Kemessie General Hospital": "ID13",
            "Liben Primary Hospital": "ID14",
            "Mekaneysus Primary Hospital": "ID15",
            "Mertolemariam Primary Hospital": "ID16",
            "Metema Primary Hospital": "ID17",
            "Nifasmewecha Primary Hospital": "ID18",
            "Queen Zewuditu Primary Hospital": "ID19",
            "Shegaw Motta General Hospital": "ID20",
            "Shewarobit Primary Hospital": "ID21",
            "University of Gondar Referral Hospital": "ID22",
            "Wogera Primary Hospital": "ID23",
        }

        df_master = load_master_mapping(MASTER_MAPPING_FILE)
        df_unmapped = df_master[df_master["IMNID Facility"].isin(expected_ids)].copy()
        df_unmapped["MOH Facility Name"] = ""
        df_unmapped["OrgUnit ID"] = ""
        df_unmapped["Match Status"] = "unmapped"
        self.assertEqual(len(df_unmapped), 23)

        resolved, audit = resolve_facility_mappings(
            df_unmapped, df_ou, min_match_score=0.72
        )

        for _, row in resolved.iterrows():
            imnid = row["IMNID Facility"]
            self.assertEqual(
                row["OrgUnit ID"],
                expected_ids[imnid],
                f"Failed smart match for {imnid}: got {row['MOH Facility Name']} ({row['OrgUnit ID']}, score={row['Match Score']})",
            )
        self.assertTrue(audit["Accepted"].all())

    def test_ground_truth_124_facilities_blind_recovery(self):
        """Benchmark Smart Mapper against all 124 resolved IMNID<->MOH pairs in master JSON."""
        df_master = load_master_mapping(MASTER_MAPPING_FILE)
        self.assertEqual(len(df_master), 124)

        df_ou = pd.DataFrame(
            {
                "OrgUnit ID": df_master["OrgUnit ID"].tolist(),
                "OrgUnit Name": df_master["MOH Facility Name"].tolist(),
                "Level": df_master["OrgUnit Level"].tolist(),
                "DHIS2 Region": df_master["Region"].tolist(),
            }
        )

        blind = df_master.copy()
        blind["MOH Facility Name"] = ""
        blind["OrgUnit ID"] = ""
        blind["Match Status"] = "unmapped"

        resolved, _ = resolve_facility_mappings(blind, df_ou, min_match_score=0.70)
        correct = (
            resolved["MOH Facility Name"].str.replace(r"\s+", " ", regex=True).str.strip().str.lower()
            == df_master["MOH Facility Name"].str.replace(r"\s+", " ", regex=True).str.strip().str.lower()
        ).sum()
        accuracy = correct / len(df_master)
        print(f"\n[benchmark] Smart Mapper blind recovery on 124 pairs: {correct}/124 ({accuracy:.1%})")
        self.assertGreaterEqual(accuracy, 0.97)


class TestSourceTagger(unittest.TestCase):
    def test_canonical_emr_and_dhis_counts_across_124_facilities(self):
        df_master = load_master_mapping(MASTER_MAPPING_FILE)
        tagged = add_source_column_to_dataframe(df_master.drop(columns=["source"], errors="ignore"))
        self.assertEqual(tagged.columns[-1], "source")
        counts = tagged["source"].value_counts().to_dict()
        self.assertEqual(counts.get("EMR"), 40)
        self.assertEqual(counts.get("DHIS"), 84)


class TestExcelHighlightingAndWebApp(unittest.TestCase):
    def test_excel_highlights_imputed_cells_only_not_explicit_zeros(self):
        import tempfile
        from openpyxl import load_workbook
        from src.tracker import export_dataset_outputs

        periods = ["201707", "201708", "201709"]
        df_raw = pd.DataFrame(
            [
                {
                    "Region": "Oromia",
                    "IMNID Facility": "Adama Teaching Hospital",
                    "MOH Facility Name": "Adama Hospital Medical College",
                    "OrgUnit ID": "vR0pLRJqPLw",
                    "OrgUnit Level": 4,
                    "Match Status": "verified",
                    "201707": 100.0,
                    "201708": 0.0,      # Explicit 0 -> MUST NOT be highlighted
                    "201709": np.nan,   # Empty -> MUST be imputed (50.0) & highlighted amber!
                    "source": "EMR",
                }
            ]
        )
        df_imp, audit = impute_empty_with_prior_average(df_raw, periods, round_decimals=2)
        coverage = pd.DataFrame([{"Data Status": "matched"}])

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = export_dataset_outputs(
                run_dir=Path(tmpdir),
                dataset_key="maternal",
                dataset_label="Maternal (Total Births)",
                value_label="Total Births",
                data_element_uid="lzhOxCHJMOV",
                df_raw_mapped=df_raw,
                df_imputed=df_imp,
                imputation_audit=audit,
                coverage_df=coverage,
                period_cols=periods,
                run_id="test_hl",
            )
            self.assertEqual(paths["excel"].name, "aggregated_admission_mothers.xlsx")
            wb = load_workbook(paths["excel"])
            self.assertEqual(wb.sheetnames, ["Sheet1"])
            ws = wb["Sheet1"]
            headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
            self.assertEqual(headers, ["region_name", "org_unit_name", 201707, 201708, 201709, "source"])
            col_zero = headers.index(201708) + 1
            col_imp = headers.index(201709) + 1
            col_src = headers.index("source") + 1

            # Explicit zero cell: value == 0, NOT amber highlighted, no comment
            c_zero = ws.cell(2, col_zero)
            self.assertEqual(c_zero.value, 0)
            self.assertNotEqual(c_zero.fill.start_color.rgb[-6:], "FFF2CC")
            self.assertIsNone(c_zero.comment)

            # Imputed cell: value == 50.0, amber fill FFF2CC, bold font, formula comment
            c_imp = ws.cell(2, col_imp)
            self.assertEqual(c_imp.value, 50.0)
            self.assertEqual(c_imp.fill.start_color.rgb[-6:], "FFF2CC")
            self.assertTrue(c_imp.font.bold)
            self.assertIsNotNone(c_imp.comment)
            self.assertIn("2 prior months", c_imp.comment.text)

            # Source column styled as EMR
            c_src = ws.cell(2, col_src)
            self.assertEqual(c_src.value, "EMR")
            self.assertEqual(c_src.fill.start_color.rgb[-6:], "E0F2FE")

    def test_fastapi_endpoints(self):
        import app as web_app

        r_idx = web_app.index()
        self.assertEqual(r_idx.status_code, 200)
        self.assertIn("aggregated_admission_mothers.xlsx", r_idx.body.decode("utf-8"))

        st = web_app.status()
        self.assertIn("files", st)
        self.assertEqual(st["default_start_period"], "201707")

        prev = web_app.preview_dataset("maternal")
        self.assertEqual(prev["filename"], "aggregated_admission_mothers.xlsx")


if __name__ == "__main__":
    unittest.main(verbosity=2)
