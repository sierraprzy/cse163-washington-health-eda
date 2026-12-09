"""
Figure-making functions. Every function saves one file and closes
its figure, so the analysis script can call them without leaking
memory or opening windows.
"""

import matplotlib
matplotlib.use("Agg")  # no display needed; figures are saved to files
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import plotly.express as px  # noqa: E402

from data_processing import clean_label  # noqa: E402
from stat_tests import paired_values  # noqa: E402

GROUP_COLORS = {"High": "#1f77b4", "Low": "#d95f02"}


def group_legend(ax, extra=None, loc="upper right", title=None):
    """Add a legend with one colour patch per income group."""
    ax.legend(handles=handles + (extra or []), loc=loc, title=title)
    handles = [Patch(color=color, label=group + "-income counties")
               for group, color in GROUP_COLORS.items()]
    ax.legend(handles=handles + (extra or []), loc=loc)


def scatter_with_fit(x, y, labels, path, r):
    """Scatter plot with a least-squares line.

    `labels` is a dict with 'x', 'y' and 'title'; `r` is the Pearson
    correlation shown in the legend.
    """
    x, y = paired_values(x, y)
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(x, y, label="County (n = {})".format(len(x)))
    ax.plot(xs, slope * xs + intercept, color="red",
            label="Linear fit (r = {:.2f})".format(r))
    ax.set_xlabel(labels["x"])
    ax.set_ylabel(labels["y"])
    ax.set_title(labels["title"])
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def histograms(series_with_titles, path):
    """Side-by-side histograms, one panel per (Series, title) pair."""
    n = len(series_with_titles)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    for ax, (values, title) in zip(np.atleast_1d(axes), series_with_titles):
        ax.hist(values.dropna(), bins=10, color="#4c72b0",
                edgecolor="white")
        ax.set_title(title)
        ax.set_ylabel("Number of counties")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def correlation_bars(r_values, path):
    """Horizontal bars of the Pearson r between income and each outcome.

    `r_values` is a Series indexed by outcome name. Bars are coloured
    by sign so better-with-income and worse-with-income stand out.
    """
    colors = ["#1b9e77" if r > 0 else "#d95f02" for r in r_values]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(list(r_values.index), r_values, color=colors)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Pearson r with median household income")
    ax.set_title("County income vs. health outcomes, WA counties")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def effect_size_bars(top, png_path, html_path):
    """Horizontal bar chart of the largest High-vs-Low differences.

    `top` is the head of the compare_groups table. A static PNG goes
    into the report; an interactive Plotly HTML copy is saved too.
    """
    data = top.copy()
    data["Measure"] = [clean_label(c) for c in data.index]
    data["Higher in"] = np.where(data["Cohen d"] > 0,
                                 "High-income counties",
                                 "Low-income counties")
    colors = [GROUP_COLORS["High"] if d > 0 else GROUP_COLORS["Low"]
              for d in data["Cohen d"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(data["Measure"], data["Cohen d"], color=colors)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Cohen's d (High-income minus Low-income counties)")
    ax.set_title("Health measures that differ most by county income group")
    group_legend(ax, loc="lower right")
    fig.tight_layout()
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    interactive = px.bar(data, x="Cohen d", y="Measure",
                         color="Higher in", orientation="h",
                         title="Measures that differ most by county "
                               "income group")
    interactive.update_yaxes(autorange="reversed")
    interactive.write_html(html_path)


def county_bars(counties, value_col, name_col, group_col, benchmark, path):
    """Bar chart of one measure for every county, sorted high to low.

    Bars are coloured by income group; a dashed line marks the state
    value (`benchmark`) when one is available.
    """
    data = counties.dropna(subset=[value_col]).sort_values(
        value_col, ascending=False)
    colors = [GROUP_COLORS.get(g, "grey") for g in data[group_col]]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(range(len(data)), data[value_col], color=colors)
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels([n.replace(" County", "") for n in data[name_col]],
                       rotation=90, fontsize=8)
    extra = []
    if benchmark is not None:
        ax.axhline(benchmark, color="black", linestyle="--")
        extra.append(Line2D([], [], color="black", linestyle="--",
                            label="Washington state value"))
    ax.set_ylabel("Poor physical health days (past 30 days)")
    ax.set_title("Poor physical health days by Washington county")
    top = max(data[value_col].max(), benchmark or 0)
    ax.set_ylim(0, top * 1.3)  # headroom so the legend hides no bars
    group_legend(ax, extra)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def group_boxplot(counties, value_col, ylabel, path):
    """Boxplot of one measure for the Low- and High-income groups."""
    low = counties.loc[counties["income_group"] == "Low", value_col]
    high = counties.loc[counties["income_group"] == "High", value_col]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.boxplot([low.dropna(), high.dropna()],
               tick_labels=["Low-income\ncounties", "High-income\ncounties"])
    ax.set_ylabel(ylabel)
    ax.set_title("Physical health by county income group")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
