"""Loading, cleaning and grouping functions for the Washington County
Health Rankings project.

Everything in this module is a small, side-effect-free function so that
each step can be unit tested on a tiny data frame (see test_analysis.py).
"""

import numpy as np
import pandas as pd

DATA_PATH = "data/county_analytic_data2025_v3.csv"
STATE = "WA"

INCOME = "Median Household Income raw value"
PHYS = "Poor Physical Health Days raw value"
MENTAL = "Frequent Mental Distress raw value"
INEQ = "Income Inequality raw value"
CORE_COLUMNS = [INCOME, PHYS, MENTAL, INEQ]

STATE_COL = "State Abbreviation"
FIPS_COL = "County FIPS Code"
NAME_COL = "Name"
GROUP_COL = "income_group"

# Health outcomes and health behaviors from County Health Rankings. Research
# question 2 compares only these, so that economic and demographic columns
# (child poverty, broadband, % female, ...) are not reported as "health
# measures".
HEALTH_MEASURES = [
    "Premature Death", "Poor or Fair Health", "Poor Physical Health Days",
    "Poor Mental Health Days", "Low Birth Weight", "Life Expectancy",
    "Premature Age-Adjusted Mortality", "Child Mortality",
    "Infant Mortality", "Frequent Physical Distress",
    "Frequent Mental Distress", "Diabetes Prevalence", "HIV Prevalence",
    "Suicides", "Injury Deaths", "Drug Overdose Deaths", "Adult Smoking",
    "Adult Obesity", "Physical Inactivity", "Excessive Drinking",
    "Insufficient Sleep", "Teen Births", "Sexually Transmitted Infections",
    "Alcohol-Impaired Driving Deaths", "Motor Vehicle Crash Deaths",
    "Firearm Fatalities", "Feelings of Loneliness",
]
HEALTH_MEASURES = [m + " raw value" for m in HEALTH_MEASURES]

# Measures with more than this share of missing counties are not compared.
MAX_MISSING_SHARE = 0.2


def load_data(path=DATA_PATH):
    """Read the County Health Rankings analytic CSV into a DataFrame.

    low_memory=False stops pandas from guessing column types in chunks,
    which matters because the file has hundreds of mixed-type columns.
    """
    return pd.read_csv(path, low_memory=False)


def coerce_numeric(df, columns):
    """Return a copy of df with `columns` converted to numbers.

    Anything that is not a number (blank cells, 'NA', a header-like
    row) becomes NaN rather than raising an error.
    """
    out = df.copy()
    out[columns] = out[columns].apply(pd.to_numeric, errors="coerce")
    return out


def get_state_rows(df, state=STATE):
    """Return every row (state summary and counties) for one state."""
    return df[df[STATE_COL] == state]


def get_counties(df, state=STATE):
    """Return only the county rows for one state.

    The file also contains a state-level summary row (County FIPS
    Code == 0) and a national row; both are dropped here.
    """
    rows = get_state_rows(df, state)
    fips = pd.to_numeric(rows[FIPS_COL], errors="coerce")
    return rows[fips > 0].copy()


def get_state_summary(df, state=STATE):
    """Return the state-level summary row (County FIPS Code == 0).

    Used as the benchmark for 'the state average' in research
    question 4. Returns None if the file has no such row.
    """
    rows = get_state_rows(df, state)
    fips = pd.to_numeric(rows[FIPS_COL], errors="coerce")
    summary = rows[fips == 0]
    if summary.empty:
        return None
    return summary.iloc[0]


def missing_report(df, columns):
    """Return the number of missing values in each of `columns`."""
    return df[columns].isna().sum()


def assign_income_group(counties, income_col=INCOME):
    """Add an 'income_group' column splitting counties at the median.

    Counties strictly above the median income are 'High'; counties at
    or below it are 'Low'. With an odd number of counties the median
    county is therefore 'Low'. Counties with no income value get NaN
    (not 'Low') so that missing data never silently joins a group.
    """
    out = counties.copy()
    cutoff = out[income_col].median()
    group = np.where(out[income_col] > cutoff, "High", "Low")
    out[GROUP_COL] = pd.Series(group, index=out.index).where(
        out[income_col].notna())
    return out


def select_measures(counties, exclude=(INCOME,),
                    max_missing=MAX_MISSING_SHARE, candidates=None):
    """Choose the 'raw value' columns that can be fairly compared.

    A column is kept if it is numeric, has at most `max_missing`
    share of missing counties, varies across counties, and is not in
    `exclude` (the income column used to form the groups). If
    `candidates` is given, only those columns (the ones present in
    `counties`) are considered; otherwise every 'raw value' column is.
    """
    raw_cols = [c for c in counties.columns if c.endswith("raw value")]
    if candidates is not None:
        raw_cols = [c for c in raw_cols if c in candidates]
    numeric = coerce_numeric(counties, raw_cols)
    keep = []
    for col in raw_cols:
        if col in exclude:
            continue
        if numeric[col].isna().mean() > max_missing:
            continue
        if not numeric[col].std() > 0:
            continue
        keep.append(col)
    return keep


def clean_label(column):
    """Strip the ' raw value' suffix for use in tables and plots."""
    return column.replace(" raw value", "")
