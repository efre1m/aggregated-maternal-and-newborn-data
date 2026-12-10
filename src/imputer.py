"""Empty-cell imputation using prior-months average while preserving explicit zeros."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def impute_empty_with_prior_average(
    df: pd.DataFrame,
    period_cols: Sequence[str],
    denominator_mode: str = "prior_non_empty",
    round_decimals: Optional[int] = 2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fill empty (NaN) monthly cells with the average of admissions in months before it.

    Rules:
      1. Explicit zeros (0 or 0.0) are preserved as 0 and NEVER overwritten.
      2. Empty cells (NaN) at chronological period index `i` (with `i` months before it):
         - Takes the average of the admissions in the months before it.
           Example: if there are 8 months before it (including any 0s), it takes
           `sum(8 prior months) / 8`.
         - Processed left-to-right chronologically, so if an earlier gap was imputed,
           subsequent months see the complete prior series.
         - `denominator_mode`:
           * `"prior_non_empty"` (default): divides by the count of non-empty prior
             months (including all 0s and earlier imputed values; excludes only
             leading blanks before a facility's first ever report). When there are
             no leading blanks, this is identically `sum(prior i months) / i`.
           * `"all_prior_columns"`: strictly divides by `i` (total number of prior
             period columns before it), treating leading blanks as 0 in the sum
             once at least one prior value exists.
         - If NO prior months have any value (e.g., first column is empty or the
           facility has not reported yet), the cell stays NaN and is logged.

    Returns:
      - df_imputed: DataFrame with empty cells imputed
      - audit_df: Row-by-row audit table of every imputed or skipped empty cell
    """
    if denominator_mode not in ("prior_non_empty", "all_prior_columns"):
        raise ValueError(
            f"Unsupported denominator_mode '{denominator_mode}'. "
            "Use 'prior_non_empty' or 'all_prior_columns'."
        )

    out = df.copy()
    ordered_periods = sorted([str(p) for p in period_cols], key=int)
    for p in ordered_periods:
        out[p] = pd.to_numeric(out[p], errors="coerce").astype(float)

    audit_records: List[Dict[str, object]] = []

    for row_idx in out.index:
        region = out.at[row_idx, "Region"] if "Region" in out.columns else ""
        imnid_name = (
            out.at[row_idx, "IMNID Facility"]
            if "IMNID Facility" in out.columns
            else out.at[row_idx, out.columns[0]]
        )
        moh_name = (
            out.at[row_idx, "MOH Facility Name"]
            if "MOH Facility Name" in out.columns
            else ""
        )

        # Work on a mutable list of floats for this facility across chronological periods
        vals = [out.at[row_idx, p] for p in ordered_periods]

        for col_idx, period in enumerate(ordered_periods):
            current_val = vals[col_idx]

            # Rule 1: Any non-null value (including explicit 0.0!) is kept as-is
            if not pd.isna(current_val):
                continue

            # Rule 2: Empty cell -> look strictly at months before it (0 .. col_idx-1)
            if col_idx == 0:
                audit_records.append(
                    {
                        "Region": region,
                        "IMNID Facility": imnid_name,
                        "MOH Facility Name": moh_name,
                        "Period": period,
                        "Prior Calendar Months": 0,
                        "Prior Non-Empty Months": 0,
                        "Prior Sum": np.nan,
                        "Imputed Value": np.nan,
                        "Status": "skipped_first_period",
                    }
                )
                continue

            prior_slice = vals[:col_idx]
            prior_valid = [v for v in prior_slice if not pd.isna(v)]

            if not prior_valid:
                audit_records.append(
                    {
                        "Region": region,
                        "IMNID Facility": imnid_name,
                        "MOH Facility Name": moh_name,
                        "Period": period,
                        "Prior Calendar Months": col_idx,
                        "Prior Non-Empty Months": 0,
                        "Prior Sum": np.nan,
                        "Imputed Value": np.nan,
                        "Status": "skipped_no_prior_data",
                    }
                )
                continue

            prior_sum = float(sum(prior_valid))
            if denominator_mode == "all_prior_columns":
                denom = col_idx
            else:
                denom = len(prior_valid)

            raw_avg = prior_sum / denom
            if round_decimals is None:
                imputed_val = raw_avg
            elif round_decimals == 0:
                imputed_val = float(round(raw_avg))
            else:
                imputed_val = round(raw_avg, round_decimals)

            vals[col_idx] = imputed_val
            out.at[row_idx, period] = imputed_val

            audit_records.append(
                {
                    "Region": region,
                    "IMNID Facility": imnid_name,
                    "MOH Facility Name": moh_name,
                    "Period": period,
                    "Prior Calendar Months": col_idx,
                    "Prior Non-Empty Months": len(prior_valid),
                    "Prior Sum": round(prior_sum, 4),
                    "Imputed Value": imputed_val,
                    "Status": "imputed",
                }
            )

    audit_df = pd.DataFrame(
        audit_records,
        columns=[
            "Region",
            "IMNID Facility",
            "MOH Facility Name",
            "Period",
            "Prior Calendar Months",
            "Prior Non-Empty Months",
            "Prior Sum",
            "Imputed Value",
            "Status",
        ],
    )
    return out, audit_df
