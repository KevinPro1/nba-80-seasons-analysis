"""
Data-quality suite for the 80-season NBA dataset, built on Great Expectations.

Codifies the same gates used across my other pipelines — uniqueness,
completeness, valid ranges, and label consistency — as a declarative,
rerunnable expectation suite. By design, four expectations FAIL on this dataset -- they are the
detectors for the anomalies documented in the README: 58 zero-margin
placeholder rows, 191 rows where the win label contradicts the sign of
the final margin, and 4 rows with a field-goal percentage outside [0, 1].

Usage:
    pip install great_expectations pandas
    python gx_quality_checks.py --input nba_combined_ml_data_with_sigmoid.csv
"""

import argparse

import great_expectations as gx
import numpy as np
import pandas as pd


def build_suite():
    E = gx.expectations
    return [
        # --- Completeness (missing-record gates) ---
        E.ExpectColumnValuesToNotBeNull(column="gameId"),
        E.ExpectColumnValuesToNotBeNull(column="gameDateTimeEst"),
        E.ExpectColumnValuesToNotBeNull(column="home_win_target"),
        E.ExpectColumnValuesToNotBeNull(column="home_teamName"),
        E.ExpectColumnValuesToNotBeNull(column="away_teamName"),
        # --- Uniqueness (duplicate detection) ---
        E.ExpectColumnValuesToBeUnique(column="gameId"),
        # --- Domain / key consistency ---
        E.ExpectColumnValuesToBeInSet(column="home_win_target", value_set=[0, 1]),
        E.ExpectColumnDistinctValuesToBeInSet(
            column="label_consistent", value_set=[0, 1]
        ),
        # --- Valid ranges (plausibility gates) ---
        E.ExpectColumnValuesToBeBetween(
            column="home_fieldGoalsPercentage", min_value=0, max_value=1
        ),
        E.ExpectColumnValuesToBeBetween(
            column="away_fieldGoalsPercentage", min_value=0, max_value=1
        ),
        E.ExpectColumnValuesToBeBetween(
            column="home_reboundsTotal", min_value=0, max_value=150
        ),
        E.ExpectColumnValuesToBeBetween(
            column="game_year", min_value=1946, max_value=2026
        ),
        E.ExpectTableRowCountToBeBetween(min_value=70000, max_value=75000),
        # --- Known-anomaly detectors (designed to FAIL on this dataset) ---
        # The NBA has no ties: a zero final margin marks a placeholder /
        # unplayed row. 58 such rows exist.
        E.ExpectColumnValuesToNotBeInSet(column="score_diff", value_set=[0]),
        # sign(final margin) must agree with the win label. 191 rows break
        # it -- only 33 are zero-margin, so 158 are genuine source conflicts.
        E.ExpectColumnValuesToBeInSet(column="label_consistent", value_set=[1]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.input, encoding="utf-8-sig")
    df["game_year"] = pd.to_datetime(df["gameDateTimeEst"], errors="coerce").dt.year
    df["label_consistent"] = (
        (np.sign(df["score_diff"]) > 0).astype(int) == df["home_win_target"]
    ).astype(int)
    print(f"Loaded {len(df):,} rows")

    context = gx.get_context(mode="ephemeral")
    batch = (
        context.data_sources.add_pandas("pandas")
        .add_dataframe_asset(name="nba_games")
        .add_batch_definition_whole_dataframe("batch")
        .get_batch(batch_parameters={"dataframe": df})
    )

    results = []
    for exp in build_suite():
        r = batch.validate(exp)
        n_bad = r.result.get("unexpected_count", 0) if r.result else 0
        results.append((exp.__class__.__name__, getattr(exp, "column", "-"), r.success, n_bad))

    print(f"\n{'Expectation':44} {'Column':28} {'Pass':5} {'Bad rows'}")
    print("-" * 92)
    passed = 0
    for name, col, ok, bad in results:
        print(f"{name:44} {str(col):28} {'PASS' if ok else 'FAIL':5} {bad if bad else ''}")
        passed += ok
    print("-" * 92)
    print(f"{passed}/{len(results)} passed. Failures are intentional detectors firing on "
          f"documented source anomalies -- see Data Quality Notes in README.md.")


if __name__ == "__main__":
    main()
