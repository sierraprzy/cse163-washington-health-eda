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

The data file is **not** modified by the code. Download the 2025 analytic
data CSV from <https://www.countyhealthrankings.org/health-data/methodology-and-sources/data-documentation>
and save it as