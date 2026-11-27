"""
HR Analytics - Employee Attrition Analysis
Core Analysis Module

Author: SAHIL KUMAR
Description: Performs comprehensive EDA and generates analytical insights
             for the HR Analytics Dashboard.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


# ══════════════════════════════════════════════════════════════════════════════
# A. OVERALL ATTRITION METRICS
# ══════════════════════════════════════════════════════════════════════════════

def get_overall_metrics(df: pd.DataFrame) -> dict:
    """
    Compute high-level KPI metrics for the HR Overview page.
    
    Returns:
        dict with total, active, left, attrition_rate, retention_rate
    """
    total = len(df)
    left = int((df['Attrition'] == 'Yes').sum())
    active = total - left
    attrition_rate = round(left / total * 100, 2) if total > 0 else 0
    retention_rate = round(100 - attrition_rate, 2)

    # Avg age, avg income, avg tenure
    avg_age = round(df['Age'].mean(), 1)
    avg_income = round(df['MonthlyIncome'].mean(), 0)
    avg_tenure = round(df['YearsAtCompany'].mean(), 1)

    return {
        'total_employees': total,
        'active_employees': active,
        'employees_left': left,
        'attrition_rate': attrition_rate,
        'retention_rate': retention_rate,
        'avg_age': avg_age,
        'avg_monthly_income': avg_income,
        'avg_years_at_company': avg_tenure
    }


def get_attrition_by_field(df: pd.DataFrame, field: str) -> pd.DataFrame:
    """
    Generic helper: compute attrition count and rate grouped by any field.
    
    Args:
        df: Cleaned DataFrame
        field: Column name to group by
        
    Returns:
        DataFrame with columns [field, Total, Left, Active, AttritionRate]
    """
    grp = df.groupby(field).agg(
        Total=('Attrition', 'count'),
        Left=('Attrition', lambda x: (x == 'Yes').sum())
    ).reset_index()
    grp['Active'] = grp['Total'] - grp['Left']
    grp['AttritionRate'] = (grp['Left'] / grp['Total'] * 100).round(2)
    grp = grp.sort_values('AttritionRate', ascending=False)
    return grp


# ══════════════════════════════════════════════════════════════════════════════
# B. DEPARTMENT-WISE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def get_department_attrition(df: pd.DataFrame) -> pd.DataFrame:
    """Department-level attrition analysis."""
    return get_attrition_by_field(df, 'Department')


def get_jobrole_attrition(df: pd.DataFrame) -> pd.DataFrame:
    """Job-role-level attrition analysis."""
    return get_attrition_by_field(df, 'JobRole')


# ══════════════════════════════════════════════════════════════════════════════
# C. SATISFACTION ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def get_satisfaction_attrition(df: pd.DataFrame, sat_col: str) -> pd.DataFrame:
    """
    Attrition rate by a satisfaction metric (1–4 scale).
    
    Args:
        df: Cleaned DataFrame
        sat_col: One of JobSatisfaction, EnvironmentSatisfaction, WorkLifeBalance
        
    Returns:
        DataFrame with [sat_col, Total, Left, AttritionRate]
    """
    label_map = {1: '1-Low', 2: '2-Medium', 3: '3-High', 4: '4-Very High'}
    temp = df.copy()
    temp[sat_col] = temp[sat_col].map(label_map)
    result = get_attrition_by_field(temp, sat_col)
    # Sort by satisfaction level (ascending)
    result = result.sort_values(sat_col)
    return result


def get_all_satisfaction_attrition(df: pd.DataFrame) -> dict:
    """Return satisfaction vs attrition for all three metrics."""
    return {
        'job_satisfaction': get_satisfaction_attrition(df, 'JobSatisfaction'),
        'env_satisfaction': get_satisfaction_attrition(df, 'EnvironmentSatisfaction'),
        'work_life_balance': get_satisfaction_attrition(df, 'WorkLifeBalance'),
    }


# ══════════════════════════════════════════════════════════════════════════════
# D. SALARY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def get_salary_comparison(df: pd.DataFrame) -> dict:
    """
    Compare monthly income between employees who left vs stayed.
    
    Returns:
        dict with avg_income_left, avg_income_stayed, median_left, median_stayed
    """
    left = df[df['Attrition'] == 'Yes']['MonthlyIncome']
    stayed = df[df['Attrition'] == 'No']['MonthlyIncome']
    return {
        'avg_income_left': round(left.mean(), 2),
        'avg_income_stayed': round(stayed.mean(), 2),
        'median_income_left': round(left.median(), 2),
        'median_income_stayed': round(stayed.median(), 2),
        'income_gap': round(stayed.mean() - left.mean(), 2)
    }


def get_salary_by_jobrole(df: pd.DataFrame) -> pd.DataFrame:
    """Average and median monthly income by job role."""
    result = df.groupby('JobRole')['MonthlyIncome'].agg(
        AvgIncome='mean',
        MedianIncome='median',
        MinIncome='min',
        MaxIncome='max',
        Count='count'
    ).reset_index()
    result['AvgIncome'] = result['AvgIncome'].round(0)
    result['MedianIncome'] = result['MedianIncome'].round(0)
    return result.sort_values('AvgIncome', ascending=False)


def get_income_band_attrition(df: pd.DataFrame) -> pd.DataFrame:
    """Attrition rate by income band."""
    if 'IncomeBand' not in df.columns:
        df = df.copy()
        df['IncomeBand'] = pd.cut(
            df['MonthlyIncome'],
            bins=[0, 3000, 6000, 10000, 100000],
            labels=['Low (<3K)', 'Medium (3K-6K)', 'High (6K-10K)', 'Very High (>10K)']
        )
    return get_attrition_by_field(df, 'IncomeBand')


# ══════════════════════════════════════════════════════════════════════════════
# E. EXPERIENCE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def get_age_group_attrition(df: pd.DataFrame) -> pd.DataFrame:
    """Attrition by age group."""
    if 'AgeGroup' not in df.columns:
        df = df.copy()
        df['AgeGroup'] = pd.cut(
            df['Age'], bins=[17, 25, 35, 45, 60],
            labels=['18-25', '26-35', '36-45', '46-60']
        )
    return get_attrition_by_field(df, 'AgeGroup')


def get_tenure_attrition(df: pd.DataFrame) -> pd.DataFrame:
    """Attrition by years at company (binned)."""
    if 'TenureBand' not in df.columns:
        df = df.copy()
        df['TenureBand'] = pd.cut(
            df['YearsAtCompany'], bins=[-1, 2, 5, 10, 100],
            labels=['0-2 yrs', '3-5 yrs', '6-10 yrs', '10+ yrs']
        )
    return get_attrition_by_field(df, 'TenureBand')


def get_overtime_attrition(df: pd.DataFrame) -> pd.DataFrame:
    """Attrition by overtime status."""
    return get_attrition_by_field(df, 'OverTime')


def get_promotion_attrition(df: pd.DataFrame) -> pd.DataFrame:
    """Attrition by years since last promotion (binned)."""
    df = df.copy()
    df['PromoBand'] = pd.cut(
        df['YearsSinceLastPromotion'],
        bins=[-1, 1, 3, 7, 100],
        labels=['0-1 yr', '2-3 yrs', '4-7 yrs', '8+ yrs']
    )
    return get_attrition_by_field(df, 'PromoBand')


def get_gender_attrition(df: pd.DataFrame) -> pd.DataFrame:
    """Attrition by gender."""
    return get_attrition_by_field(df, 'Gender')


def get_marital_attrition(df: pd.DataFrame) -> pd.DataFrame:
    """Attrition by marital status."""
    return get_attrition_by_field(df, 'MaritalStatus')


def get_travel_attrition(df: pd.DataFrame) -> pd.DataFrame:
    """Attrition by business travel frequency."""
    return get_attrition_by_field(df, 'BusinessTravel')


# ══════════════════════════════════════════════════════════════════════════════
# F. PERFORMANCE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def get_performance_attrition(df: pd.DataFrame) -> pd.DataFrame:
    """Attrition rate by performance rating."""
    label_map = {1: '1-Low', 2: '2-Good', 3: '3-Excellent', 4: '4-Outstanding'}
    temp = df.copy()
    temp['PerformanceRating'] = temp['PerformanceRating'].map(label_map)
    return get_attrition_by_field(temp, 'PerformanceRating')


def get_performance_distribution(df: pd.DataFrame) -> pd.Series:
    """Distribution of performance ratings."""
    return df['PerformanceRating'].value_counts().sort_index()


# ══════════════════════════════════════════════════════════════════════════════
# G. RETENTION RISK ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def identify_high_risk_segments(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify employee segments with the highest attrition risk.
    Returns a summary table sorted by attrition rate.
    """
    segments = []

    # By department
    dept = get_department_attrition(df)
    for _, row in dept.iterrows():
        segments.append({
            'Segment': 'Department',
            'Group': row['Department'],
            'Total': row['Total'],
            'Left': row['Left'],
            'AttritionRate': row['AttritionRate']
        })

    # By job role
    role = get_jobrole_attrition(df)
    for _, row in role.iterrows():
        segments.append({
            'Segment': 'Job Role',
            'Group': row['JobRole'],
            'Total': row['Total'],
            'Left': row['Left'],
            'AttritionRate': row['AttritionRate']
        })

    # By age group
    age = get_age_group_attrition(df)
    for _, row in age.iterrows():
        segments.append({
            'Segment': 'Age Group',
            'Group': str(row['AgeGroup']),
            'Total': row['Total'],
            'Left': row['Left'],
            'AttritionRate': row['AttritionRate']
        })

    result = pd.DataFrame(segments).sort_values('AttritionRate', ascending=False)
    return result.reset_index(drop=True)


def generate_hr_recommendations(df: pd.DataFrame) -> list:
    """
    Generate data-driven HR recommendations based on actual dataset findings.
    
    Returns:
        List of dicts with recommendation, evidence, priority, category
    """
    recommendations = []
    metrics = get_overall_metrics(df)

    # ── Overtime ────────────────────────────────────────────────────────
    ot = get_overtime_attrition(df)
    ot_yes = ot[ot['OverTime'] == 'Yes']['AttritionRate'].values
    ot_no = ot[ot['OverTime'] == 'No']['AttritionRate'].values
    if len(ot_yes) and len(ot_no):
        ot_diff = round(ot_yes[0] - ot_no[0], 1)
        if ot_diff > 5:
            recommendations.append({
                'category': '⏰ Workload Management',
                'priority': 'HIGH',
                'finding': f"Employees working overtime show {ot_diff}% higher attrition "
                           f"({ot_yes[0]:.1f}% vs {ot_no[0]:.1f}%).",
                'recommendation': (
                    "Implement workload audits and overtime caps. Introduce flexible "
                    "working hours, remote work policies, and mandatory compensatory time-off "
                    "to reduce burnout and improve work-life balance."
                )
            })

    # ── Salary ──────────────────────────────────────────────────────────
    sal = get_salary_comparison(df)
    if sal['income_gap'] > 500:
        recommendations.append({
            'category': '💰 Compensation Strategy',
            'priority': 'HIGH',
            'finding': f"Employees who left earned on average \${sal['avg_income_left']:,.0f}/month "
                       f"vs \${sal['avg_income_stayed']:,.0f}/month for those who stayed "
                       f"(gap: \${sal['income_gap']:,.0f}).",
            'recommendation': (
                "Conduct a compensation benchmarking exercise against industry standards. "
                "Develop a structured pay review cycle, merit-based salary increments, "
                "and transparent pay bands to remain competitive in the talent market."
            )
        })

    # ── Promotion ───────────────────────────────────────────────────────
    promo = get_promotion_attrition(df)
    high_promo = promo[promo['PromoBand'].isin(['4-7 yrs', '8+ yrs'])]
    if not high_promo.empty and high_promo['AttritionRate'].max() > 20:
        recommendations.append({
            'category': '📈 Career Development',
            'priority': 'HIGH',
            'finding': (
                f"Employees with 4+ years since their last promotion show significantly "
                f"higher attrition (up to {high_promo['AttritionRate'].max():.1f}%)."
            ),
            'recommendation': (
                "Create clear and transparent career progression frameworks. Implement "
                "regular promotion review cycles (annual at minimum), mentorship programs, "
                "and Individual Development Plans (IDPs) to give employees a visible career path."
            )
        })

    # ── Satisfaction ────────────────────────────────────────────────────
    js = get_satisfaction_attrition(df, 'JobSatisfaction')
    low_js = js[js['JobSatisfaction'].str.startswith('1')]
    if not low_js.empty and low_js['AttritionRate'].values[0] > 20:
        recommendations.append({
            'category': '😊 Employee Engagement',
            'priority': 'MEDIUM',
            'finding': (
                f"Employees with low job satisfaction (Level 1) show "
                f"{low_js['AttritionRate'].values[0]:.1f}% attrition rate."
            ),
            'recommendation': (
                "Launch quarterly pulse surveys to continuously measure employee engagement. "
                "Act on survey results with visible follow-through. Invest in employee "
                "recognition programs, team building activities, and meaningful work assignments."
            )
        })

    # ── Young employees ─────────────────────────────────────────────────
    age = get_age_group_attrition(df)
    young = age[age['AgeGroup'] == '18-25']
    if not young.empty and young['AttritionRate'].values[0] > 20:
        recommendations.append({
            'category': '🎓 Early Career Retention',
            'priority': 'MEDIUM',
            'finding': (
                f"Employees aged 18-25 show {young['AttritionRate'].values[0]:.1f}% "
                f"attrition rate — the highest among age groups."
            ),
            'recommendation': (
                "Develop structured onboarding and early-career development programs. "
                "Offer graduate rotational programs, mentoring, skill-building workshops, "
                "and competitive entry-level compensation to retain young talent."
            )
        })

    # ── Short-tenure employees ──────────────────────────────────────────
    tenure = get_tenure_attrition(df)
    new_emp = tenure[tenure['TenureBand'] == '0-2 yrs']
    if not new_emp.empty and new_emp['AttritionRate'].values[0] > 20:
        recommendations.append({
            'category': '🚀 Onboarding & Integration',
            'priority': 'HIGH',
            'finding': (
                f"Employees with 0-2 years tenure show "
                f"{new_emp['AttritionRate'].values[0]:.1f}% attrition — "
                f"a critical early-exit risk."
            ),
            'recommendation': (
                "Strengthen the onboarding experience with a 90-day structured integration plan. "
                "Assign buddy mentors, set clear 30-60-90 day goals, and conduct regular "
                "check-ins during the first year to ensure new employees feel valued and supported."
            )
        })

    # ── Department-specific ─────────────────────────────────────────────
    dept = get_department_attrition(df)
    top_dept = dept.iloc[0]
    if top_dept['AttritionRate'] > metrics['attrition_rate']:
        recommendations.append({
            'category': f"🏢 Department: {top_dept['Department']}",
            'priority': 'MEDIUM',
            'finding': (
                f"{top_dept['Department']} has the highest attrition rate at "
                f"{top_dept['AttritionRate']:.1f}% (above company average of "
                f"{metrics['attrition_rate']:.1f}%)."
            ),
            'recommendation': (
                f"Conduct focused stay interviews and exit interview analysis in "
                f"{top_dept['Department']}. Identify department-specific pain points "
                f"and develop targeted retention plans in collaboration with department leadership."
            )
        })

    # ── Travel ─────────────────────────────────────────────────────────
    travel = get_travel_attrition(df)
    freq_travel = travel[travel['BusinessTravel'] == 'Travel_Frequently']
    no_travel = travel[travel['BusinessTravel'] == 'Non-Travel']
    if not freq_travel.empty and not no_travel.empty:
        travel_diff = freq_travel['AttritionRate'].values[0] - no_travel['AttritionRate'].values[0]
        if travel_diff > 5:
            recommendations.append({
                'category': '✈️ Business Travel Policy',
                'priority': 'LOW',
                'finding': (
                    f"Frequent business travelers have {travel_diff:.1f}% higher attrition "
                    f"than non-travelers."
                ),
                'recommendation': (
                    "Review business travel policies. Provide adequate travel allowances, "
                    "reimbursements, and recovery time. Consider virtual meeting alternatives "
                    "where feasible to reduce travel fatigue."
                )
            })

    return recommendations


def get_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute correlation matrix between numeric columns and AttritionFlag.
    
    Returns:
        Correlation DataFrame
    """
    num_df = df.select_dtypes(include=[np.number])
    # Keep only relevant columns
    relevant = [
        'AttritionFlag', 'Age', 'MonthlyIncome', 'YearsAtCompany',
        'YearsSinceLastPromotion', 'JobSatisfaction', 'EnvironmentSatisfaction',
        'WorkLifeBalance', 'OverTime_Enc', 'JobLevel', 'TotalWorkingYears',
        'PerformanceRating', 'TrainingTimesLastYear', 'DistanceFromHome'
    ]
    available = [c for c in relevant if c in num_df.columns]
    return num_df[available].corr()


if __name__ == "__main__":
    # Quick test
    import sys
    sys.path.insert(0, '.')
    from src.data_cleaning import run_full_pipeline

    df = run_full_pipeline()
    metrics = get_overall_metrics(df)
    print("\n📊 KEY METRICS:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    recs = generate_hr_recommendations(df)
    print(f"\n💡 Generated {len(recs)} recommendations")
    for r in recs:
        print(f"  [{r['priority']}] {r['category']}")
