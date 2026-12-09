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

The data file `data/county_analytic_data2025_v3.csv` is already in this repo. To get a fresh copy, download the 2025 analytic data CSV from
<https://www.countyhealthrankings.org/health-data/methodology-and-sources/data-documentation>
and save it under that name.

## Files

- `analysis.py`: main program. Runs the EDA and research questions 1-4 and saves results to `results/`.
- `data_processing.py`: loads and cleans the data, keeps Washington counties, and splits them into high and low income groups.
- `stat_tests.py`: statistics functions (correlations, t-tests, effect sizes).
- `plotting.py`: makes and saves the charts.
- `test_analysis.py`: tests, using the small file `test_data/mini_counties.csv`.
- `requirements.txt`: the libraries you need.

## How to run

Run these commands from the repo's root folder:

```bash
pip install -r requirements.txt
python analysis.py
python test_analysis.py
```

`analysis.py` prints the results and saves the charts and tables to `results/`. The tests print `All tests passed.` if every check succeeds.