"""Run the four research questions on the Washington County Health
Rankings data and write tables and figures to results/.

Usage:  python analysis.py [path/to/county_analytic_data2025_v3.csv]
"""

import os
import sys

import pandas as pd

import data_processing as dp
import plotting
import stat_tests as st

OUT_DIR = "results"
# The z-score check flags Whitman County (highest inequality; home of a
# large university) and King County (lowest mental distress). RQ3 is
# re-run without each of them, and without both.
SENSITIVITY_COUNTIES = ["Whitman County", "King County"]
# Health outcomes correlated with income for RQ1.
RQ1_OUTCOMES = [dp.PHYS, "Poor or Fair Health raw value",
                "Poor Mental Health Days raw value", dp.MENTAL,
                "Premature Death raw value", "Life Expectancy raw value"]
TOP_N = 10
FORMAT = "{:.4g}".format  # keeps tiny p-values readable (not 0.000)


def heading(text):
    """Print a section heading."""
    print("\n" + "=" * 60 + "\n" + text + "\n" + "=" * 60)


def prepare(df):
    """Filter to Washington counties and convert columns to numbers.

    Returns (counties, state_summary). Every 'raw value' column is made
    numeric so later steps never see strings.
    """
    counties = dp.get_counties(df)
    raw_cols = [c for c in counties.columns if c.endswith("raw value")]
    counties = dp.coerce_numeric(counties, raw_cols)
    summary = dp.get_state_summary(df)
    if summary is not None:
        summary = pd.to_numeric(summary[dp.CORE_COLUMNS],
                                errors="coerce")
    print("Rows:", len(df), "| Columns:", len(df.columns))
    print("Washington counties:", len(counties))
    return counties, summary


def run_eda(counties):
    """Missing values and summary statistics for the core variables."""
    heading("EDA: missing values and summary statistics")
    print(dp.missing_report(counties, dp.CORE_COLUMNS))
    summary = counties[dp.CORE_COLUMNS].describe().round(2)
    print(summary.to_string())
    for col in (dp.INEQ, dp.INCOME):
        top = counties.nlargest(3, col)[[dp.NAME_COL, col]]
        print("\nHighest", dp.clean_label(col) + ":")
        print(top.to_string(index=False))
    summary.to_csv(os.path.join(OUT_DIR, "eda_summary.csv"))


def run_rq1(counties):
    """RQ1: association of income with each health outcome."""
    heading("RQ1: median household income vs. health outcomes")
    outcomes = [c for c in RQ1_OUTCOMES if c in counties.columns]
    rows = {}
    for col in outcomes:
        rows[dp.clean_label(col)] = st.correlate(counties[dp.INCOME],
                                                 counties[col])
    table = pd.DataFrame(rows).T
    table["n"] = table["n"].astype(int)
    print(table.to_string(float_format=FORMAT))
    table.to_csv(os.path.join(OUT_DIR, "rq1_income_correlations.csv"))
    plotting.correlation_bars(
        table["r"], os.path.join(OUT_DIR, "rq1_income_correlations.png"))
    plotting.scatter_with_fit(
        counties[dp.INCOME], counties[dp.PHYS],
        {"x": "Median household income ($)",
         "y": "Poor physical health days (past 30 days)",
         "title": "Income vs. poor physical health days, WA counties"},
        os.path.join(OUT_DIR, "income_vs_physical.png"),
        rows[dp.clean_label(dp.PHYS)]["r"])
    return table


def run_rq2(counties):
    """RQ2: which measures differ most between income groups."""
    heading("RQ2: High- vs. low-income counties")
    counties = dp.assign_income_group(counties)
    print(counties[dp.GROUP_COL].value_counts())
    measures = dp.select_measures(counties,
                                  candidates=dp.HEALTH_MEASURES)
    table = st.compare_groups(counties, measures, dp.GROUP_COL)
    table.to_csv(os.path.join(OUT_DIR, "rq2_group_comparison.csv"))
    shown = table.head(TOP_N).copy()
    shown.index = [dp.clean_label(c) for c in shown.index]
    print("\nLargest differences (Cohen's d):")
    print(shown.to_string(float_format=FORMAT))
    print("\nTests run:", len(table))
    print("Significant at p < 0.05 (uncorrected):",
          int((table["p"] < 0.05).sum()))
    print("Significant after Bonferroni (p < 0.05 / {}):".format(len(table)),
          int((table["p (Bonferroni)"] < 0.05).sum()))
    plotting.group_boxplot(
        counties, dp.PHYS, "Poor physical health days (past 30 days)",
        os.path.join(OUT_DIR, "boxplot_physical_by_group.png"))
    plotting.effect_size_bars(
        table.head(TOP_N),
        os.path.join(OUT_DIR, "effect_sizes.png"),
        os.path.join(OUT_DIR, "effect_sizes.html"))
    return counties, table


def run_rq3(counties):
    """RQ3: inequality vs. mental distress, with and without income."""
    heading("RQ3: income inequality vs. frequent mental distress")
    plain = st.correlate(counties[dp.INEQ], counties[dp.MENTAL])
    print("Pearson r = {:.3f}, p = {:.4g} (n = {})".format(
        plain["r"], plain["p"], plain["n"]))
    print("Spearman rho = {:.3f}, p = {:.4g}".format(
        plain["rho"], plain["p_rho"]))

    for col in (dp.INEQ, dp.MENTAL):
        check = st.check_assumptions(counties[col])
        flagged = [counties.loc[i, dp.NAME_COL] for i in check["outliers"]]
        print("{} | Shapiro p = {:.4f} | outliers (|z|>3): {}".format(
            dp.clean_label(col), check["shapiro_p"], flagged or "none"))

    without = {}
    drops = [[name] for name in SENSITIVITY_COUNTIES]
    drops.append(SENSITIVITY_COUNTIES)
    for dropped in drops:
        kept = counties[~counties[dp.NAME_COL].isin(dropped)]
        result = st.correlate(kept[dp.INEQ], kept[dp.MENTAL])
        label = " and ".join(dropped)
        without[label] = result
        print("Without {}: r = {:.3f}, p = {:.4g}, rho = {:.3f}, "
              "p = {:.4g} (n = {})".format(
                  label, result["r"], result["p"], result["rho"],
                  result["p_rho"], result["n"]))

    ineq = counties[dp.INEQ]
    mental = counties[dp.MENTAL]
    income = counties[dp.INCOME]
    r_part, p_part, n_part = st.partial_correlation(ineq, mental, income)
    r_rank, p_rank, n_rank = st.partial_correlation(
        ineq, mental, income, method="spearman")
    print("Partial r (control income) = {:.3f}, p = {:.4g}, n = {}".format(
        r_part, p_part, n_part))
    print("Rank-based partial r = {:.3f}, p = {:.4g}".format(
        r_rank, p_rank))

    plotting.scatter_with_fit(
        counties[dp.INEQ], counties[dp.MENTAL],
        {"x": "Income inequality (80th/20th percentile ratio)",
         "y": "Frequent mental distress (proportion of adults)",
         "title": "Income inequality vs. frequent mental distress, "
                  "WA counties"},
        os.path.join(OUT_DIR, "inequality_vs_mental_distress.png"),
        plain["r"])
    plotting.histograms(
        [(counties[dp.INEQ], "Income inequality"),
         (counties[dp.MENTAL], "Frequent mental distress")],
        os.path.join(OUT_DIR, "rq3_histograms.png"))
    return {"pearson": plain, "without_sensitivity": without,
            "partial": (r_part, p_part), "rank_partial": (r_rank, p_rank)}


def run_rq4(counties, state_summary):
    """RQ4: counties with the most poor physical health days."""
    heading("RQ4: poor physical health days across counties")
    print(counties[dp.PHYS].describe().round(2))
    top = counties.nlargest(5, dp.PHYS)[
        [dp.NAME_COL, dp.PHYS, dp.INCOME, dp.GROUP_COL]]
    print("\nHighest five counties:")
    print(top.to_string(index=False))

    if state_summary is not None:
        state_income = state_summary[dp.INCOME]
        state_phys = state_summary[dp.PHYS]
        source = "state summary row"
    else:
        state_income = counties[dp.INCOME].median()
        state_phys = counties[dp.PHYS].median()
        source = "median of counties (no state row in file)"
    below = int((top[dp.INCOME] < state_income).sum())
    print("\nState benchmark ({}): income = {:,.0f}, "
          "physical health days = {:.2f}".format(
              source, state_income, state_phys))
    print("{} of the top {} counties have income below the state "
          "benchmark".format(below, len(top)))
    all_below = int((counties[dp.INCOME] < state_income).sum())
    print("For context, {} of all {} counties are below it".format(
        all_below, len(counties)))
    print("{} of the top {} counties are in the Low-income group".format(
        int((top[dp.GROUP_COL] == "Low").sum()), len(top)))
    plotting.county_bars(counties, dp.PHYS, dp.NAME_COL, dp.GROUP_COL,
                         state_phys,
                         os.path.join(OUT_DIR, "physical_health_days.png"))
    return top


def main(path=dp.DATA_PATH):
    """Run the whole analysis and save outputs under results/."""
    os.makedirs(OUT_DIR, exist_ok=True)
    df = dp.load_data(path)
    counties, state_summary = prepare(df)
    run_eda(counties)
    run_rq1(counties)
    counties, table = run_rq2(counties)
    run_rq3(counties)
    run_rq4(counties, state_summary)
    print("\nDone. Tables and figures are in:", OUT_DIR + "/")


if __name__ == "__main__":
    main(*sys.argv[1:2])
