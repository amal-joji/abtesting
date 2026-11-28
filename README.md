# A/B Testing Pipeline for User Retention

An end-to-end Python A/B testing simulation and statistical analysis pipeline (`ABT/ab.py`) that generates synthetic user interaction data, stores and queries it via SQLite, and evaluates retention lift using hypothesis testing and confidence intervals.

---

## Repository Structure

```text
abtesting/
├── ABT/
│   └── ab.py          # Data generation, SQLite ETL, SRM check, and A/B test script
├── tests/
│   └── test_ab.py     # Unit tests for pipeline, SRM check, and statistics
├── CHANGELOG.md
└── requirements.txt
```

---

## Pipeline Overview

### 1. Data Generation & SQL Loading (`generate_mock_data`)
- Seeds NumPy (`np.random.seed(42)`) and generates **52,000** synthetic user records.
- Splits users 50/50 into **Control (`A`)** and **Treatment (`B`)** variants.
- Simulates binary `retained` outcomes (`1` = retained, `0` = churned):
  - Control (`A`) retention rate: **25.0%** (`0.250`)
  - Treatment (`B`) retention rate: **26.7%** (`0.267`, a ~6.8% relative improvement)
- Generates `session_duration_sec` from $\mathcal{N}(120, 30^2)$ (cast to `int`).
- Writes the dataset into an in-memory SQLite database (`:memory:`) table named `user_interactions`.

### 2. SQL Extraction & Filtering (`extract_and_transform`)
- Queries `variant`, `retained`, and `session_duration_sec` from `user_interactions` using `pandas.read_sql_query`, filtering out non-positive durations (`WHERE session_duration_sec > 0`).

### 3. Statistical Analysis (`run_ab_test`)
- Computes group sample sizes, retention rates, **absolute difference**, and **relative improvement (%)**.
- Runs **Welch's two-sample t-test** (`scipy.stats.ttest_ind(..., equal_var=False)`) to obtain the t-statistic and p-value.
- Calculates the **95% confidence interval** (`alpha=0.05`, unequal variance) for the difference in means using `statsmodels.stats.api.CompareMeans.tconfint_diff`.
- Evaluates statistical significance at $\alpha = 0.05$ (`p_value < 0.05`) and prints a formatted summary report.

---

## Prerequisites & Dependencies

- Python 3.x
- `pandas`
- `numpy`
- `scipy`
- `statsmodels`
- `sqlite3` (included in the Python standard library)

Install required packages:

```bash
pip install pandas numpy scipy statsmodels
```

---

## Usage

Run the script from the repository root:

```bash
python ABT/ab.py
```

Optional CLI arguments allow customizing the simulation:

```bash
python ABT/ab.py --users 100000 --control-rate 0.24 --treatment-rate 0.27 --alpha 0.01 --seed 123
```

Run the unit tests:

```bash
python -m unittest discover -s tests
```
