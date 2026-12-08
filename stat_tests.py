"""Statistical helpers: correlations, partial correlation, effect sizes
and multiple-comparison correction.

These functions take plain pandas Series / arrays and return numbers or
small tables, so each one can be checked against a hand calculation in
test_analysis.py.
"""

import numpy as np
import pandas as pd
from scipy import stats

OUTLIER_Z = 3.0


def paired_values(*series):
    """Drop every row in which any of the given Series is missing.

    Using one shared set of rows keeps n identical across statistics.
    """
    frame = pd.concat(series, axis=1).dropna()
    return [frame.iloc[:, i] for i in range(frame.shape[1])]


def correlate(x, y):
    """Pearson and Spearman correlation of x and y.

    Returns a dict with r, p, rho, p_rho and n, using only counties
    where both values are present.
    """
    x, y = paired_values(x, y)
    r, p = stats.pearsonr(x, y)
    rho, p_rho = stats.spearmanr(x, y)
    return {"n": len(x), "r": r, "p": p, "rho": rho, "p_rho": p_rho}


def partial_correlation(x, y, control, method="pearson"):
    """Correlation of x and y after removing the linear effect of control.

    Both x and y are regressed on `control`; the correlation of the two
    sets of residuals is the partial correlation. With method="spearman"
    all three variables are converted to ranks first (a rank-based
    partial correlation). The p-value uses a t distribution with
    n - 3 degrees of freedom (n - 2 minus one controlled variable).

    Returns (r, p, n).
    """
    x, y, control = paired_values(x, y, control)
    if method == "spearman":
        x, y, control = x.rank(), y.rank(), control.rank()
    n = len(x)
    res_x = x - np.polyval(np.polyfit(control, x, 1), control)
    res_y = y - np.polyval(np.polyfit(control, y, 1), control)
    r = float(np.corrcoef(res_x, res_y)[0, 1])
    if abs(r) >= 1:
        return r, 0.0, n
    t_stat = r * np.sqrt((n - 3) / (1 - r ** 2))
    p = float(2 * stats.t.sf(abs(t_stat), n - 3))
    return r, p, n


def zscores(values):
    """Standardise a Series using the sample standard deviation."""
    return (values - values.mean()) / values.std()


def check_assumptions(values):
    """Check normality and outliers for one variable.

    Returns the Shapiro-Wilk p-value and the index labels of
    observations more than OUTLIER_Z standard deviations from the mean.
    """
    values = values.dropna()
    shapiro_p = stats.shapiro(values)[1]
    outliers = values.index[zscores(values).abs() > OUTLIER_Z]
    return {"shapiro_p": shapiro_p, "outliers": list(outliers)}


def cohens_d(a, b):
    """Cohen's d: difference in means divided by the pooled SD.

    Positive when `a` has the larger mean. Returns NaN if either group
    has fewer than two observations or there is no variation.
    """
    a = pd.Series(a, dtype=float).dropna()
    b = pd.Series(b, dtype=float).dropna()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled_var = (((len(a) - 1) * a.var(ddof=1)
                   + (len(b) - 1) * b.var(ddof=1))
                  / (len(a) + len(b) - 2))
    if pooled_var == 0:
        return np.nan
    return (a.mean() - b.mean()) / np.sqrt(pooled_var)


def bonferroni_threshold(alpha, n_tests):
    """Bonferroni-corrected significance threshold: alpha / n_tests.
    """
    return alpha / n_tests


def bonferroni_adjust(p_values):
    """Bonferroni-adjusted p-values: each p multiplied by the number of
    tests (capped at 1).

    Comparing an adjusted p to 0.05 is the same as comparing the raw p
    to 0.05 / n_tests. It is needed because dozens of measures are
    tested at once, so some would look 'significant' purely by chance
    (multiple hypothesis testing). NaN p-values stay NaN and are not
    counted as tests.
    """
    p = np.asarray(p_values, dtype=float)
    n_tests = int(pd.Series(p).notna().sum())
    return np.minimum(p * n_tests, 1.0)


def compare_groups(counties, measures, group_col, high="High", low="Low"):
    """Compare every measure between the High and Low income groups.

    For each measure, report both group means, the difference, Cohen's
    d (effect size), a t-test p-value (Welch version, which does not
    assume equal variances), its Bonferroni-adjusted value, and a
    Mann-Whitney U p-value (a nonparametric check that does not assume
    normality). Rows are sorted by the absolute size of d.
    """
    hi = counties[counties[group_col] == high]
    lo = counties[counties[group_col] == low]
    rows = {}
    for col in measures:
        a, b = hi[col].dropna(), lo[col].dropna()
        if len(a) < 2 or len(b) < 2:
            continue
        d = cohens_d(a, b)
        if np.isnan(d):
            continue
        p = stats.ttest_ind(a, b, equal_var=False).pvalue
        p_mwu = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
        rows[col] = {"High mean": a.mean(), "Low mean": b.mean(),
                     "Difference": a.mean() - b.mean(),
                     "Cohen d": d, "p": p, "p (Mann-Whitney)": p_mwu}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table["p (Bonferroni)"] = bonferroni_adjust(table["p"].to_numpy())
    order = table["Cohen d"].abs().sort_values(ascending=False).index
    return table.loc[order]
