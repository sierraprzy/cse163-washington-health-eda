import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
from scipy import stats
import plotly.express as px

def main():
    df = pd.read_csv("data/county_analytic_data2025_v3.csv",
                                             low_memory=False)

    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    wa_df = df[df["State Abbreviation"] == "WA"]
    counties = wa_df[
        pd.to_numeric(wa_df["County FIPS Code"], errors="coerce") > 0
    ].copy()
    print("Washington counties:", len(counties))

    cols = [
        "Median Household Income raw value",
        "Poor Physical Health Days raw value",
        "Frequent Mental Distress raw value",
        "Income Inequality raw value",
    ]
    counties[cols] = counties[cols].apply(pd.to_numeric, errors="coerce")

    print("\nMissing values:")
    print(counties[cols].isna().sum())
    print("\nSummary:")
    print(counties[cols].describe().round(2))

    inc = "Median Household Income raw value"
    phys = "Poor Physical Health Days raw value"
    ineq = "Income Inequality raw value"

    print("\nHighest inequality:")
    print(counties.nlargest(3, ineq)[["Name", ineq]])
    print("\nHighest income:")
    print(counties.nlargest(3, inc)[["Name", inc]])

    os.makedirs("results", exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    r = counties[inc].corr(counties[phys])
    slope, intercept = np.polyfit(counties[inc], counties[phys], 1)
    xs = np.linspace(counties[inc].min(), counties[inc].max(), 50)

    ax.scatter(counties[inc], counties[phys], label="County")
    ax.plot(xs, slope * xs + intercept, color="red",
            label="Linear fit (r = {:.2f})".format(r))
    ax.legend()
    ax.set_xlabel("Median household income ($)")
    ax.set_ylabel("Poor physical health days (past 30 days)")
    ax.set_title("Income vs. poor physical health days, WA counties")
    fig.savefig("results/income_vs_physical.png")
    print("\nr =", round(counties[inc].corr(counties[phys]), 2))

    median_income = counties[inc].median()
    counties["income_group"] = np.where(counties[inc] > median_income,
                                        "High", "Low")
    print("\n", counties["income_group"].value_counts())

    raw_cols = [c for c in counties.columns if c.endswith("raw value")]
    counties[raw_cols] = counties[raw_cols].apply(pd.to_numeric,
                                                  errors="coerce")
    measures = [
        c for c in raw_cols
        if c != inc
        and counties[c].isna().mean() <= 0.2
        and counties[c].std() > 0
    ]
    print("Measures compared:", len(measures))

    group_means = counties.groupby("income_group")[measures].mean()
    difference = group_means.loc["High"] - group_means.loc["Low"]
    effect = difference / counties[measures].std()

    table = pd.DataFrame({
        "High mean": group_means.loc["High"],
        "Low mean": group_means.loc["Low"],
        "Effect size": effect,
    }).dropna()
    order = table["Effect size"].abs().sort_values(ascending=False).index
    print("\nLargest High vs. Low differences:")
    print(table.loc[order].head(10).round(2))

    top = table.loc[order].head(10).reset_index()
    top.columns = ["Measure", "High mean", "Low mean", "Effect size"]
    top["Measure"] = top["Measure"].str.replace(" raw value", "")
    top["Higher in"] = np.where(top["Effect size"] > 0,
                                "High-income counties",
                                "Low-income counties")
    fig = px.bar(top, x="Effect size", y="Measure", color="Higher in",
                 orientation="h",
                 title="Measures that differ most by county income group")
    fig.update_yaxes(autorange="reversed")
    fig.write_html("results/effect_sizes.html")

    lone = "Frequent Mental Distress raw value"

    # RQ3: inequality vs. mental distress
    r3, p3 = stats.pearsonr(counties[ineq], counties[lone])
    rho, p_rho = stats.spearmanr(counties[ineq], counties[lone])
    print("\nPearson r = {:.3f}, p = {:.4g}".format(r3, p3))
    print("Spearman rho = {:.3f}, p = {:.4g}".format(rho, p_rho))

    for col in [ineq, lone]:
        z = (counties[col] - counties[col].mean()) / counties[col].std()
        print(col, "| Shapiro p = {:.4f}".format(stats.shapiro(counties[col])[1]),
              "| outliers (|z|>3):", int((z.abs() > 3).sum()))

    no_whit = counties[counties["Name"] != "Whitman County"]
    r_nw, p_nw = stats.pearsonr(no_whit[ineq], no_whit[lone])
    print("Without Whitman: r = {:.3f}, p = {:.4g}".format(r_nw, p_nw))

    # partial correlation, controlling for income
    n = len(counties)
    res_i = counties[ineq] - np.polyval(
        np.polyfit(counties[inc], counties[ineq], 1), counties[inc])
    res_l = counties[lone] - np.polyval(
        np.polyfit(counties[inc], counties[lone], 1), counties[inc])
    r_part = np.corrcoef(res_i, res_l)[0, 1]
    t_stat = r_part * np.sqrt((n - 3) / (1 - r_part ** 2))
    p_part = 2 * stats.t.sf(abs(t_stat), n - 3)
    print("Partial r = {:.3f}, p = {:.4g}".format(r_part, p_part))

    # RQ4: counties with the most poor physical health days
    print("\n", counties.nlargest(5, phys)[["Name", phys, inc, "income_group"]])

    # figures for RQ3
    fig, ax = plt.subplots(figsize=(7, 5))
    slope, intercept = np.polyfit(counties[ineq], counties[lone], 1)
    xs = np.linspace(counties[ineq].min(), counties[ineq].max(), 50)
    ax.scatter(counties[ineq], counties[lone], label="County")
    ax.plot(xs, slope * xs + intercept, color="red",
            label="Linear fit (r = {:.2f})".format(r3))
    ax.legend()
    ax.set_xlabel("Income inequality (80th/20th percentile ratio)")
    ax.set_ylabel("Frequent mental distress (proportion of adults)")
    ax.set_title("Income inequality vs. frequent mental distress, WA counties")
    fig.tight_layout()
    fig.savefig("results/inequality_vs_mental_distress.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(counties[ineq], bins=10)
    axes[0].set_title("Income inequality")
    axes[1].hist(counties[lone], bins=10)
    axes[1].set_title("Frequent mental distress")
    fig.tight_layout()
    fig.savefig("results/rq3_histograms.png")

    ranks = counties[[inc, ineq, lone]].rank()
    ri = ranks[ineq] - np.polyval(
        np.polyfit(ranks[inc], ranks[ineq], 1), ranks[inc])
    rl = ranks[lone] - np.polyval(
        np.polyfit(ranks[inc], ranks[lone], 1), ranks[inc])
    r_rank = np.corrcoef(ri, rl)[0, 1]
    t_rank = r_rank * np.sqrt((n - 3) / (1 - r_rank ** 2))
    p_rank = 2 * stats.t.sf(abs(t_rank), n - 3)
    print("Rank-based partial r = {:.3f}, p = {:.4g}".format(r_rank, p_rank))

    summary = counties[cols].describe().round(2)

    summary.rename(
        columns={
            "Median Household Income raw value": "Median Household Income ($)",
            "Poor Physical Health Days raw value": "Poor Physical Health Days",
            "Frequent Mental Distress raw value": "Frequent Mental Distress",
            "Income Inequality raw value": "Income Inequality"
        },
        inplace=True
    )

    print(summary)

if __name__ == '__main__':
    main()
