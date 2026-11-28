import argparse
from typing import Any, Dict
import pandas as pd
import numpy as np
import sqlite3
import scipy.stats as stats
import statsmodels.stats.api as sms

# ==========================================
# STEP 1: Data Generation & SQL Pipeline
# ==========================================
def generate_mock_data(
    db_conn: sqlite3.Connection,
    n_users: int = 52000,
    control_retention_rate: float = 0.250,
    treatment_retention_rate: float = 0.267,
    seed: int = 42,
) -> int:
    """
    Generates synthetic user interaction records and loads them into a SQL database.
    Defaults to 52,000 records engineered to reflect a ~6.8% relative improvement in user retention.
    """
    np.random.seed(seed)
    
    # Assign users to Control (A) or Treatment (B) roughly 50/50
    variants = np.random.choice(['A', 'B'], size=n_users, p=[0.5, 0.5])
    
    # Generate binary retention outcomes (1 = retained, 0 = churned)
    retention = np.where(
        variants == 'A',
        np.random.binomial(1, control_retention_rate, n_users),
        np.random.binomial(1, treatment_retention_rate, n_users)
    )
    
    # Create Pandas DataFrame
    df = pd.DataFrame({
        'user_id': range(1, n_users + 1),
        'variant': variants,
        'retained': retention,
        'session_duration_sec': np.random.normal(120, 30, n_users).astype(int) # Extra metric
    })
    
    # Load into SQL database
    df.to_sql('user_interactions', db_conn, if_exists='replace', index=False)
    print(f"[*] Successfully loaded {n_users} records into SQL database.")
    return n_users

# ==========================================
# STEP 2: Data Extraction using SQL & Pandas
# ==========================================
def extract_and_transform(db_conn: sqlite3.Connection) -> pd.DataFrame:
    """Extracts data via SQL and prepares it for Pandas analysis."""
    
    query = """
        SELECT 
            variant,
            retained,
            session_duration_sec
        FROM 
            user_interactions
        WHERE 
            session_duration_sec > 0 
    """
    # Use Pandas to execute the SQL query
    df_clean = pd.read_sql_query(query, db_conn)
    return df_clean

# ==========================================
# STEP 3: Statistical Testing (t-tests & CIs)
# ==========================================
def check_sample_ratio_mismatch(
    df: pd.DataFrame,
    expected_ratio: float = 0.5,
    srm_alpha: float = 0.001,
) -> Dict[str, Any]:
    """Runs a chi-square goodness-of-fit test to detect Sample Ratio Mismatch (SRM)."""
    counts = df['variant'].value_counts()
    n_control = int(counts.get('A', 0))
    n_treatment = int(counts.get('B', 0))
    total = n_control + n_treatment

    if total == 0:
        return {'chi2_stat': 0.0, 'p_value': 1.0, 'has_srm': False}

    expected = [total * expected_ratio, total * (1.0 - expected_ratio)]
    chi2_stat, p_value = stats.chisquare([n_control, n_treatment], f_exp=expected)
    has_srm = bool(p_value < srm_alpha)
    return {
        'chi2_stat': float(chi2_stat),
        'p_value': float(p_value),
        'has_srm': has_srm,
    }


def estimate_required_sample_size(
    baseline_rate: float,
    mde_relative: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Estimates required sample size per variant using normal-approximation power analysis."""
    if not (0 < baseline_rate < 1) or mde_relative <= 0:
        raise ValueError("baseline_rate must be in (0, 1) and mde_relative must be positive.")
    treatment_rate = baseline_rate * (1.0 + mde_relative)
    effect_size = sms.proportion_effectsize(treatment_rate, baseline_rate)
    sample_size = sms.NormalIndPower().solve_power(
        effect_size=abs(effect_size),
        power=power,
        alpha=alpha,
        ratio=1.0,
    )
    return int(np.ceil(sample_size))


def run_ab_test(df: pd.DataFrame, alpha: float = 0.05) -> Dict[str, Any]:
    """Runs a 2-sample t-test and calculates confidence intervals."""
    
    # Separate the data into control and treatment groups
    control = df[df['variant'] == 'A']['retained']
    treatment = df[df['variant'] == 'B']['retained']
    
    # Calculate basic metrics
    control_mean = float(control.mean())
    treatment_mean = float(treatment.mean())
    absolute_diff = treatment_mean - control_mean
    relative_improvement = (absolute_diff / control_mean) * 100 if control_mean > 0 else 0.0
    
    # 1. T-Test for Statistical Significance
    # Note: For large sample binary data, a 2-sample t-test is mathematically valid 
    # and nearly identical to a Z-test for proportions.
    t_stat, p_value = stats.ttest_ind(treatment, control, equal_var=False)
    
    # 2. Confidence Intervals
    cm = sms.CompareMeans(sms.DescrStatsW(treatment), sms.DescrStatsW(control))
    lower_bound, upper_bound = cm.tconfint_diff(alpha=alpha, usevar='unequal')
    significant = bool(p_value < alpha)
    
    # Print Output Summary
    print("\n" + "="*45)
    print("      A/B TEST RESULTS: USER RETENTION")
    print("="*45)
    print(f"Control (A) Retention:    {control_mean:.4%} (N={len(control)})")
    print(f"Treatment (B) Retention:  {treatment_mean:.4%} (N={len(treatment)})")
    print("-" * 45)
    print(f"Absolute Difference:      +{absolute_diff:.4%}")
    print(f"Relative Improvement:     +{relative_improvement:.2f}%")
    print("-" * 45)
    print(f"T-Statistic:              {t_stat:.4f}")
    print(f"P-Value:                  {p_value:.5f}")
    print(f"{int((1 - alpha) * 100)}% Confidence Interval:  [{lower_bound:.4%}, {upper_bound:.4%}]")
    print("="*45)
    
    if significant:
        print("\nConclusion: The result is STATISTICALLY SIGNIFICANT.")
        print("We can reject the null hypothesis. The treatment caused a measurable lift.")
    else:
        print("\nConclusion: The result is NOT statistically significant.")

    return {
        'control_n': len(control),
        'treatment_n': len(treatment),
        'control_mean': control_mean,
        'treatment_mean': treatment_mean,
        'absolute_diff': absolute_diff,
        'relative_improvement': relative_improvement,
        't_stat': float(t_stat),
        'p_value': float(p_value),
        'ci_lower': float(lower_bound),
        'ci_upper': float(upper_bound),
        'significant': significant,
    }

# ==========================================
# Execution
# ==========================================
def parse_args() -> argparse.Namespace:
    """Parses CLI arguments for configuring the A/B test simulation."""
    parser = argparse.ArgumentParser(description="Run user retention A/B testing pipeline.")
    parser.add_argument("--users", type=int, default=52000, help="Number of synthetic users to generate")
    parser.add_argument("--control-rate", type=float, default=0.250, help="Baseline control retention rate")
    parser.add_argument("--treatment-rate", type=float, default=0.267, help="Treatment retention rate")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # Initialize an in-memory SQLite database
    conn = sqlite3.connect(':memory:')

    try:
        # Run the pipeline
        generate_mock_data(
            conn,
            n_users=args.users,
            control_retention_rate=args.control_rate,
            treatment_retention_rate=args.treatment_rate,
            seed=args.seed,
        )
        analytics_df = extract_and_transform(conn)
        srm = check_sample_ratio_mismatch(analytics_df)
        print(f"[*] SRM Check: chi2={srm['chi2_stat']:.4f}, p={srm['p_value']:.5f}, detected={srm['has_srm']}")
        run_ab_test(analytics_df, alpha=args.alpha)
    finally:
        # Close connection
        conn.close()