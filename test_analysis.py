"""
Tests for the Washington County Health Rankings project.

Strategy: (1) unit tests with tiny hand-built inputs whose correct
answers can be worked out on paper, (2) cross-checks of the statistics
against independent formulas, and (3) an end-to-end run on a 10-county
fixture (test_data/mini_counties.csv) that has the same column layout as
the real file, including state/national summary rows, an out-of-state
county, a constant column and a mostly-empty column.

Run with:  python test_analysis.py
Each test uses plain assert statements, so a failure stops the program
and shows which check failed.
"""

import os
import shutil

import numpy as np
import pandas as pd

import analysis
import data_processing as dp
import stat_tests as st

FIXTURE = os.path.join("test_data", "mini_counties.csv")


def close(a, b, tol=1e-9):
    """True if two numbers are equal up to rounding error."""
    return abs(a - b) <= tol


def load_counties():
    """Fixture counties, prepared exactly as the real analysis does."""
    return analysis.prepare(dp.load_data(FIXTURE))[0]


# ---------------------------------------------------------------- loading

def test_get_counties_keeps_only_state_county_rows():
    result = dp.get_counties(dp.load_data(FIXTURE))
    assert len(result) == 10
    assert set(result[dp.STATE_COL]) == {"WA"}
    assert (result[dp.FIPS_COL] > 0).all()
    assert "Washington" not in set(result[dp.NAME_COL])


# --------------------------------------------------------------- grouping

def test_assign_income_group_splits_at_median():
    df = pd.DataFrame({dp.INCOME: [1.0, 2.0, 3.0, 4.0, 5.0]})
    out = dp.assign_income_group(df)
    assert out[dp.GROUP_COL].tolist() == ["Low", "Low", "Low", "High",
                                          "High"]


def test_select_measures_drops_constant_sparse_and_income():
    chosen = dp.select_measures(load_counties())
    assert dp.INCOME not in chosen
    assert "Constant raw value" not in chosen   # no variation
    assert "Sparse raw value" not in chosen     # 90% missing
    assert dp.PHYS in chosen and "Smoking raw value" in chosen


def test_select_measures_limits_to_health_candidates():
    counties = load_counties()
    chosen = dp.select_measures(counties, candidates=dp.HEALTH_MEASURES)
    assert set(chosen) == {dp.PHYS, dp.MENTAL}   # Smoking is not listed
    assert all(c in dp.HEALTH_MEASURES for c in chosen)


# ------------------------------------------------------------ correlation

def test_correlate_perfect_negative_relationship():
    counties = load_counties()
    result = st.correlate(counties[dp.INCOME], counties[dp.PHYS])
    assert result["n"] == 10
    assert close(result["r"], -1.0)
    assert close(result["rho"], -1.0)
    assert result["p"] < 0.001


def test_partial_correlation_matches_textbook_formula():
    rng = np.random.default_rng(0)
    z = pd.Series(rng.normal(size=40))
    x = z + pd.Series(rng.normal(size=40))
    y = 0.5 * z + 0.4 * x + pd.Series(rng.normal(size=40))
    r_xy = np.corrcoef(x, y)[0, 1]
    r_xz = np.corrcoef(x, z)[0, 1]
    r_yz = np.corrcoef(y, z)[0, 1]
    expected = (r_xy - r_xz * r_yz) / np.sqrt((1 - r_xz ** 2)
                                              * (1 - r_yz ** 2))
    r, p, n = st.partial_correlation(x, y, z)
    assert close(r, expected)
    assert n == 40
    assert 0 < p < 0.05


def test_cohens_d_known_value():
    # means 5 and 2, both variances 1 -> pooled SD 1 -> d = 3
    assert close(st.cohens_d([4, 5, 6], [1, 2, 3]), 3.0)
    assert close(st.cohens_d([1, 2, 3], [4, 5, 6]), -3.0)


def test_cohens_d_handles_degenerate_groups():
    assert np.isnan(st.cohens_d([1], [1, 2, 3]))
    assert np.isnan(st.cohens_d([2, 2, 2], [2, 2, 2]))


def test_bonferroni_threshold_divides_alpha_by_number_of_tests():
    assert close(st.bonferroni_threshold(0.05, 20), 0.0025)


def test_compare_groups_orders_by_effect_and_has_right_signs():
    df = pd.DataFrame({
        "g": ["High"] * 4 + ["Low"] * 4,
        "big raw value": [10, 11, 12, 13, 1, 2, 3, 4],
        "none raw value": [1, 2, 3, 4, 2, 1, 4, 3],
        "neg raw value": [1, 2, 3, 4, 5, 6, 7, 8],
    })
    table = st.compare_groups(df, ["none raw value", "big raw value",
                                   "neg raw value"], "g")
    assert table.index[0] == "big raw value"
    assert close(table.loc["big raw value", "Difference"], 9.0)
    assert table.loc["neg raw value", "Cohen d"] < 0
    assert close(table.loc["none raw value", "Cohen d"], 0.0)
    assert table.loc["big raw value", "p"] < 0.001
    assert 0 < table.loc["big raw value", "p (Mann-Whitney)"] < 0.05
    # with 3 tests, adjusted p is exactly 3 times the raw p (up to 1)
    assert close(table.loc["big raw value", "p (Bonferroni)"],
                 3 * table.loc["big raw value", "p"])


def test_full_pipeline_runs_and_writes_outputs():
    analysis.OUT_DIR = "test_results"
    analysis.main(FIXTURE)
    for name in ["eda_summary.csv", "rq1_income_correlations.csv",
                 "rq1_income_correlations.png", "rq2_group_comparison.csv",
                 "income_vs_physical.png",
                 "effect_sizes.png", "effect_sizes.html",
                 "boxplot_physical_by_group.png",
                 "inequality_vs_mental_distress.png",
                 "rq3_histograms.png", "physical_health_days.png"]:
        assert os.path.getsize(os.path.join("test_results", name)) > 0, name
    analysis.OUT_DIR = "results"
    shutil.rmtree("test_results")


def main():
    """Run every test. The first failed assert stops the program."""
    test_get_counties_keeps_only_state_county_rows()
    test_assign_income_group_splits_at_median()
    test_select_measures_drops_constant_sparse_and_income()
    test_select_measures_limits_to_health_candidates()
    test_correlate_perfect_negative_relationship()
    test_partial_correlation_matches_textbook_formula()
    test_cohens_d_known_value()
    test_cohens_d_handles_degenerate_groups()
    test_bonferroni_threshold_divides_alpha_by_number_of_tests()
    test_compare_groups_orders_by_effect_and_has_right_signs()
    test_full_pipeline_runs_and_writes_outputs()
    print("All tests passed.")


if __name__ == "__main__":
    main()
