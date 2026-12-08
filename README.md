# Income, Inequality and Health in Washington State Counties

CSE 163 final project. Uses the 2025 County Health Rankings & Roadmaps
analytic data to study how median household income and income inequality
relate to physical and mental health across Washington's 39 counties.

## Research questions

1. How is county income associated with overall health outcomes?
2. Which health measures differ most between high- and low-income counties?
3. Is income inequality associated with frequent mental distress, and does
   that hold after controlling for median household income?
4. How do poor physical health days vary across counties, and do the
   counties with the highest values have lower incomes than the state?

(The report states the answers; this repository reproduces them.)

## Setup

Requires Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

### Data

The code reads the data file but never changes it. The file
`data/county_analytic_data2025_v3.csv` is already included in this
repository, so no download is needed. To get a fresh copy, download the
2025 analytic data CSV from
<https://www.countyhealthrankings.org/health-data/methodology-and-sources/data-documentation>
and save it as `data/county_analytic_data2025_v3.csv`.

## Files

| File | What it does |
| --- | --- |
| `analysis.py` | The runnable program (main method pattern). Filters the data to Washington counties, runs the EDA and research questions 1-4, prints results, and saves every table and figure to `results/`. |
| `data_processing.py` | Loading and cleaning: reads the CSV, keeps Washington county rows, gets the state summary row, converts columns to numbers, splits counties into High/Low income groups at the median, and picks which health measures to compare. |
| `stat_tests.py` | Statistics: Pearson/Spearman correlation, partial correlation (controlling for income), normality and outlier checks, Cohen's d, Welch t-test, Mann-Whitney U, and Bonferroni correction. |
| `plotting.py` | Figure functions (scatter plots with trend lines, histograms, bar charts, boxplot). Each saves one file to `results/`. |
| `test_analysis.py` | Tests. Checks each function against answers worked out by hand, and runs the full pipeline on a small test file. |
| `test_data/mini_counties.csv` | A 10-county test file with the same columns as the real data, plus a state row, a national row, an out-of-state county, a constant column and a mostly empty column. |
| `requirements.txt` | Python libraries needed. |

## How to run

Run every command from the repository's root folder, because the code
uses paths relative to it.

1. Install the libraries:

   ```bash
   pip install -r requirements.txt
   ```

2. Run the analysis:

   ```bash
   python analysis.py
   ```

   This prints the results for each research question and writes these
   files to `results/`:

   | Output | Research question |
   | --- | --- |
   | `eda_summary.csv` | EDA summary statistics |
   | `rq1_income_correlations.csv`, `rq1_income_correlations.png`, `income_vs_physical.png` | RQ1 |
   | `rq2_group_comparison.csv`, `effect_sizes.png`, `effect_sizes.html`, `boxplot_physical_by_group.png` | RQ2 |
   | `inequality_vs_mental_distress.png`, `rq3_histograms.png` | RQ3 |
   | `physical_health_days.png` | RQ4 |

   To use a data file somewhere else, pass its path:
   `python analysis.py path/to/file.csv`.

3. Run the tests:

   ```bash
   python test_analysis.py
   ```

   It prints `All tests passed.` if every check succeeds. It writes
   temporary output to `test_results/` and deletes the folder at the end.

4. Check code style (optional):

   ```bash
   flake8 *.py
   ```
