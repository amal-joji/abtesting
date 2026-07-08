import pandas as pd
import numpy as np
import sqlite3
import scipy.stats as stats
import statsmodels.stats.api as sms

# ==========================================
# STEP 1: Data Generation & SQL Pipeline
# ==========================================
def generate_mock_data(db_conn):
    """
    Generates 50,000+ user interaction records and loads them into a SQL database.
    Engineered to reflect a ~6.8% relative improvement in user retention.
    """
    np.random.seed(42)
    n_users = 52000
    
    # Base retention rate is 25.0%. 
    # A 6.8% relative improvement means the treatment rate should be 25.0 * 1.068 = 26.7%
    control_retention_rate = 0.250
    treatment_retention_rate = 0.267 
    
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

# ==========================================
# STEP 2: Data Extraction using SQL & Pandas
# ==========================================
def extract_and_transform(db_conn):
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
def run_ab_test(df):
    """Runs a 2-sample t-test and calculates confidence intervals."""
    
    # Separate the data into control and treatment groups
    control = df[df['variant'] == 'A']['retained']
    treatment = df[df['variant'] == 'B']['retained']
    
    # Calculate basic metrics
    control_mean = control.mean()
    treatment_mean = treatment.mean()
    absolute_diff = treatment_mean - control_mean
    relative_improvement = (absolute_diff / control_mean) * 100
    
    # 1. T-Test for Statistical Significance
    # Note: For large sample binary data, a 2-sample t-test is mathematically valid 
    # and nearly identical to a Z-test for proportions.
    t_stat, p_value = stats.ttest_ind(treatment, control, equal_var=False)
    
    # 2. Confidence Intervals
    cm = sms.CompareMeans(sms.DescrStatsW(treatment), sms.DescrStatsW(control))
    lower_bound, upper_bound = cm.tconfint_diff(alpha=0.05, usevar='unequal')
    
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
    print(f"95% Confidence Interval:  [{lower_bound:.4%}, {upper_bound:.4%}]")
    print("="*45)
    
    if p_value < 0.05:
        print("\nConclusion: The result is STATISTICALLY SIGNIFICANT.")
        print("We can reject the null hypothesis. The treatment caused a measurable lift.")
    else:
        print("\nConclusion: The result is NOT statistically significant.")

# ==========================================
# Execution
# ==========================================
if __name__ == "__main__":
    # Initialize an in-memory SQLite database
    conn = sqlite3.connect(':memory:')
    
    # Run the pipeline
    generate_mock_data(conn)
    analytics_df = extract_and_transform(conn)
    run_ab_test(analytics_df)
    
    # Close connection
    conn.close()