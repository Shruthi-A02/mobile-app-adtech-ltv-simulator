import numpy as np
import pandas as pd
from scipy import stats

def generate_mock_voodoo_data(num_users=10000):
    """
    Generates a realistic mobile app dataset simulating user cohorts,
    ad impressions, clicks, and in-app purchase revenue.
    """
    np.random.seed(42)
    
    user_ids = [f"VDO-{100000 + i}" for i in range(num_users)]
    
    # 60% Variant A (Standard Ad Refresh), 40% Variant B (Optimized Ad Refresh)
    variants = np.random.choice(['Variant A', 'Variant B'], size=num_users, p=[0.6, 0.4])
    
    # Generate Ad Impressions using a negative binomial distribution (highly realistic for casual apps)
    ad_impressions = np.random.negative_binomial(n=5, p=0.05, size=num_users)
    
    # Generate Ad Clicks based on impressions and realistic click-through probabilities (CTR ~2-4%)
    ctr_base = np.where(variants == 'Variant A', 0.025, 0.038) # Variant B has higher engagement
    ad_clicks = np.random.binomial(n=ad_impressions, p=ctr_base)
    
    # Generate Days Active (User Retention proxy)
    days_active = np.random.geometric(p=0.15, size=num_users).clip(1, 30)
    
    # Generate In-App Purchase Revenue (most casual users spend 0, few spend high)
    iap_revenue = np.random.exponential(scale=1.5, size=num_users)
    iap_revenue = np.where(np.random.rand(num_users) > 0.05, 0.0, iap_revenue) # Only 5% conversion rate
    
    df = pd.DataFrame({
        'User_ID': user_ids,
        'Test_Group': variants,
        'Impressions': ad_impressions,
        'Clicks': ad_clicks,
        'Days_Active': days_active,
        'IAP_Revenue_EUR': np.round(iap_revenue, 2)
    })
    return df

def calculate_growth_kpis(df):
    """
    Processes the raw data to extract growth optimization metrics
    such as CTR, ARPU, and projected Lifetime Value (LTV).
    """
    print("\n--- CALCULATING CORE PERFORMANCE MARKETING METRICS ---")
    
    # 1. Click-Through Rate (CTR)
    total_impressions = df['Impressions'].sum()
    total_clicks = df['Clicks'].sum()
    global_ctr = (total_clicks / total_impressions) * 100
    print(f"Global App Ad CTR: {global_ctr:.2f}%")
    
    # 2. Average Revenue Per User (ARPU)
    estimated_ad_value = df['Clicks'] * 0.12 # Simulating 0.12 EUR Cost-Per-Click
    df['Total_Revenue'] = df['IAP_Revenue_EUR'] + estimated_ad_value
    
    arpu = df['Total_Revenue'].mean()
    print(f"Average Revenue Per User (ARPU): {arpu:.4f} EUR")
    
    # 3. User Lifetime Value (LTV) Approximation using linear retention factors
    df['Projected_LTV'] = df['Total_Revenue'] * (df['Days_Active'] * 1.25)
    
    summary_by_group = df.groupby('Test_Group').agg(
        Total_Users=('User_ID', 'count'),
        Avg_CTR=('Clicks', lambda x: (x.sum() / df.loc[x.index, 'Impressions'].sum()) * 100),
        Avg_Revenue=('Total_Revenue', 'mean'),
        Avg_Projected_LTV=('Projected_LTV', 'mean')
    ).reset_index()
    
    print("\nPerformance Comparison Table:")
    print(summary_by_group.to_string(index=False))
    return df

def run_ab_test_significance(df):
    """
    Executes an independent two-sample t-test to check if the 
    Variant B ad optimization yields statistically higher revenue.
    """
    print("\n--- RUNNING STATISTICAL A/B TESTING HYPOTHESIS ---")
    
    group_a = df[df['Test_Group'] == 'Variant A']['Total_Revenue']
    group_b = df[df['Test_Group'] == 'Variant B']['Total_Revenue']
    
    t_stat, p_value = stats.ttest_ind(group_a, group_b, equal_var=False)
    
    print(f"Calculated T-Statistic: {t_stat:.4f}")
    print(f"Calculated P-Value: {p_value:.6f}")
    
    if p_value < 0.05:
        print("RESULT: Statistically Significant! Reject the null hypothesis.")
        print("Recommendation: Roll out Variant B globally to maximize growth monetization yield.")
    else:
        print("RESULT: Not Statistically Significant. Retain Variant A control tracking layout.")

if __name__ == "__main__":
    print("Launching Voodoo Ad Tech Optimization Engine...")
    raw_data = generate_mock_voodoo_data(num_users=10000)
    processed_data = calculate_growth_kpis(raw_data)
    run_ab_test_significance(processed_data)
