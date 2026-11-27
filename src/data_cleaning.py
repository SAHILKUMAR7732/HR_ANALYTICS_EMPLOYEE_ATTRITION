"""
HR Analytics - Employee Attrition Analysis
Data Cleaning and Preprocessing Module

Author: SAHIL KUMAR
Description: Cleans and preprocesses the IBM HR Analytics dataset for analysis.
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')


def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Load the HR dataset from a CSV file.
    If file not found, generates a synthetic dataset for demonstration.
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        DataFrame with raw employee data
    """
    if os.path.exists(filepath):
        print(f"✅ Loading dataset from: {filepath}")
        df = pd.read_csv(filepath)
        df._is_synthetic = False
    else:
        print("⚠️  Dataset not found. Generating synthetic dataset for demonstration.")
        print("   See data/README.md for instructions to download the real dataset.")
        df = generate_synthetic_dataset()
        df._is_synthetic = True
    
    return df


def generate_synthetic_dataset(n_employees: int = 1470, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic HR dataset that mirrors the IBM HR Analytics dataset structure.
    This is clearly labeled as synthetic/simulated data.
    
    Args:
        n_employees: Number of employee records to generate
        random_state: Random seed for reproducibility
        
    Returns:
        Synthetic DataFrame matching IBM HR dataset structure
    """
    np.random.seed(random_state)
    rng = np.random.default_rng(random_state)

    departments = ['Sales', 'Research & Development', 'Human Resources']
    dept_weights = [0.30, 0.65, 0.05]

    job_roles = {
        'Sales': ['Sales Executive', 'Sales Representative', 'Manager'],
        'Research & Development': [
            'Research Scientist', 'Laboratory Technician',
            'Manufacturing Director', 'Research Director', 'Healthcare Representative'
        ],
        'Human Resources': ['Human Resources', 'Manager']
    }

    education_fields = ['Life Sciences', 'Medical', 'Marketing',
                        'Technical Degree', 'Human Resources', 'Other']
    business_travel = ['Non-Travel', 'Travel_Rarely', 'Travel_Frequently']
    marital_status = ['Single', 'Married', 'Divorced']

    dept_col = rng.choice(departments, size=n_employees, p=dept_weights)

    # Base attrition probability by department
    base_attrition = {
        'Sales': 0.21,
        'Research & Development': 0.14,
        'Human Resources': 0.19
    }

    rows = []
    emp_id = 1
    for i in range(n_employees):
        dept = dept_col[i]
        role = rng.choice(job_roles[dept])
        age = int(rng.integers(18, 61))
        years_at_company = int(rng.integers(0, min(age - 18, 40) + 1))
        years_in_role = int(rng.integers(0, years_at_company + 1))
        years_since_promo = int(rng.integers(0, years_in_role + 1))
        years_with_mgr = int(rng.integers(0, years_at_company + 1))
        total_working_years = int(years_at_company + rng.integers(0, 20))
        num_companies = int(rng.integers(0, min(total_working_years // 2 + 1, 10)))
        job_level = int(rng.integers(1, 6))
        job_satisfaction = int(rng.integers(1, 5))
        env_satisfaction = int(rng.integers(1, 5))
        wlb = int(rng.integers(1, 5))
        overtime = rng.choice(['Yes', 'No'], p=[0.28, 0.72])
        monthly_income_base = {1: 2500, 2: 4000, 3: 6500, 4: 10000, 5: 15000}
        income = int(monthly_income_base[job_level] + rng.integers(-500, 3000))
        income = max(1009, income)
        perf_rating = int(rng.choice([3, 4], p=[0.85, 0.15]))
        salary_hike = int(rng.integers(11, 26))
        stock_option = int(rng.integers(0, 4))
        training_times = int(rng.integers(0, 7))
        daily_rate = int(rng.integers(102, 1500))
        hourly_rate = int(rng.integers(30, 101))
        monthly_rate = int(rng.integers(2094, 26999))
        distance_home = int(rng.integers(1, 30))
        education = int(rng.integers(1, 6))
        edu_field = rng.choice(education_fields)
        travel = rng.choice(business_travel, p=[0.15, 0.71, 0.14])
        marital = rng.choice(marital_status, p=[0.32, 0.46, 0.22])
        gender = rng.choice(['Male', 'Female'], p=[0.60, 0.40])
        rel_satisfaction = int(rng.integers(1, 5))
        job_involvement = int(rng.integers(1, 5))

        # Attrition probability influenced by factors
        p_attr = base_attrition[dept]
        if overtime == 'Yes':
            p_attr += 0.12
        if job_satisfaction <= 2:
            p_attr += 0.08
        if wlb <= 2:
            p_attr += 0.06
        if years_since_promo > 5:
            p_attr += 0.05
        if income < 3000:
            p_attr += 0.07
        if marital == 'Single':
            p_attr += 0.05
        p_attr = min(p_attr, 0.75)
        attrition = rng.choice(['Yes', 'No'], p=[p_attr, 1 - p_attr])

        rows.append({
            'Age': age,
            'Attrition': attrition,
            'BusinessTravel': travel,
            'DailyRate': daily_rate,
            'Department': dept,
            'DistanceFromHome': distance_home,
            'Education': education,
            'EducationField': edu_field,
            'EmployeeCount': 1,
            'EmployeeNumber': emp_id,
            'EnvironmentSatisfaction': env_satisfaction,
            'Gender': gender,
            'HourlyRate': hourly_rate,
            'JobInvolvement': job_involvement,
            'JobLevel': job_level,
            'JobRole': role,
            'JobSatisfaction': job_satisfaction,
            'MaritalStatus': marital,
            'MonthlyIncome': income,
            'MonthlyRate': monthly_rate,
            'NumCompaniesWorked': num_companies,
            'Over18': 'Y',
            'OverTime': overtime,
            'PercentSalaryHike': salary_hike,
            'PerformanceRating': perf_rating,
            'RelationshipSatisfaction': rel_satisfaction,
            'StandardHours': 80,
            'StockOptionLevel': stock_option,
            'TotalWorkingYears': total_working_years,
            'TrainingTimesLastYear': training_times,
            'WorkLifeBalance': wlb,
            'YearsAtCompany': years_at_company,
            'YearsInCurrentRole': years_in_role,
            'YearsSinceLastPromotion': years_since_promo,
            'YearsWithCurrManager': years_with_mgr
        })
        emp_id += 1

    df = pd.DataFrame(rows)
    df.attrs['is_synthetic'] = True
    return df


def inspect_dataset(df: pd.DataFrame) -> dict:
    """
    Perform initial inspection of the dataset.
    
    Args:
        df: Raw DataFrame
        
    Returns:
        Dictionary of inspection results
    """
    report = {}

    print("\n" + "="*60)
    print("📊 DATASET INSPECTION REPORT")
    print("="*60)

    # Shape
    report['shape'] = df.shape
    print(f"\n📐 Shape: {df.shape[0]} rows × {df.shape[1]} columns")

    # Missing values
    missing = df.isnull().sum()
    report['missing_values'] = missing[missing > 0].to_dict()
    print(f"\n🔍 Missing Values: {missing.sum()} total")
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("   ✅ No missing values found")

    # Duplicate rows
    dups = df.duplicated().sum()
    report['duplicates'] = dups
    print(f"\n👥 Duplicate Rows: {dups}")

    # Data types
    report['dtypes'] = df.dtypes.to_dict()
    print(f"\n📋 Data Types:")
    print(df.dtypes.value_counts())

    # Constant columns (zero variance)
    const_cols = [c for c in df.columns if df[c].nunique() == 1]
    report['constant_columns'] = const_cols
    print(f"\n🔒 Constant Columns (single unique value): {const_cols}")

    # Cardinality of categorical columns
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    print(f"\n🏷️  Categorical Columns ({len(cat_cols)}):")
    for col in cat_cols:
        print(f"   {col}: {df[col].nunique()} unique → {df[col].unique()[:5]}")

    return report


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and preprocess the HR dataset.
    
    Steps:
    1. Remove constant / redundant columns
    2. Handle missing values
    3. Remove duplicates
    4. Fix data types
    5. Create derived features
    6. Encode categorical variables (binary)
    
    Args:
        df: Raw DataFrame
        
    Returns:
        Cleaned DataFrame
    """
    print("\n" + "="*60)
    print("🧹 CLEANING DATASET")
    print("="*60)

    df_clean = df.copy()

    # ── 1. Remove constant / redundant columns ────────────────────────
    # EmployeeCount and StandardHours are always 1 / 80 → no analytical value
    # Over18 is always 'Y' → no variation
    redundant_cols = ['EmployeeCount', 'StandardHours', 'Over18']
    cols_to_drop = [c for c in redundant_cols if c in df_clean.columns]
    df_clean.drop(columns=cols_to_drop, inplace=True)
    print(f"\n✂️  Dropped constant columns: {cols_to_drop}")

    # ── 2. Handle missing values ──────────────────────────────────────
    missing_before = df_clean.isnull().sum().sum()
    if missing_before > 0:
        # Fill numerical with median (robust to outliers)
        num_cols = df_clean.select_dtypes(include=[np.number]).columns
        df_clean[num_cols] = df_clean[num_cols].fillna(df_clean[num_cols].median())
        # Fill categorical with mode
        cat_cols = df_clean.select_dtypes(include=['object']).columns
        for col in cat_cols:
            df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
        print(f"✅ Filled {missing_before} missing values (numeric→median, categorical→mode)")
    else:
        print("✅ No missing values to handle")

    # ── 3. Remove duplicate rows ──────────────────────────────────────
    dups = df_clean.duplicated().sum()
    if dups > 0:
        df_clean.drop_duplicates(inplace=True)
        print(f"✅ Removed {dups} duplicate rows")
    else:
        print("✅ No duplicate rows found")

    # ── 4. Fix data types ─────────────────────────────────────────────
    # Ensure numeric columns are correct types
    int_cols = [
        'Age', 'DailyRate', 'DistanceFromHome', 'Education',
        'EmployeeNumber', 'EnvironmentSatisfaction', 'HourlyRate',
        'JobInvolvement', 'JobLevel', 'JobSatisfaction', 'MonthlyIncome',
        'MonthlyRate', 'NumCompaniesWorked', 'PercentSalaryHike',
        'PerformanceRating', 'RelationshipSatisfaction', 'StockOptionLevel',
        'TotalWorkingYears', 'TrainingTimesLastYear', 'WorkLifeBalance',
        'YearsAtCompany', 'YearsInCurrentRole', 'YearsSinceLastPromotion',
        'YearsWithCurrManager'
    ]
    for col in int_cols:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce').astype('Int64')
    print("✅ Data types corrected")

    # ── 5. Create derived / enriched features ─────────────────────────
    # Age groups for segmentation
    df_clean['AgeGroup'] = pd.cut(
        df_clean['Age'],
        bins=[17, 25, 35, 45, 60],
        labels=['18-25', '26-35', '36-45', '46-60']
    )

    # Income band for salary analysis
    df_clean['IncomeBand'] = pd.cut(
        df_clean['MonthlyIncome'],
        bins=[0, 3000, 6000, 10000, 100000],
        labels=['Low (<3K)', 'Medium (3K-6K)', 'High (6K-10K)', 'Very High (>10K)']
    )

    # Career satisfaction composite score (average of satisfaction metrics)
    sat_cols = ['JobSatisfaction', 'EnvironmentSatisfaction',
                'WorkLifeBalance', 'RelationshipSatisfaction']
    available_sat = [c for c in sat_cols if c in df_clean.columns]
    if available_sat:
        df_clean['SatisfactionScore'] = df_clean[available_sat].mean(axis=1).round(2)

    # Tenure band
    df_clean['TenureBand'] = pd.cut(
        df_clean['YearsAtCompany'],
        bins=[-1, 2, 5, 10, 100],
        labels=['0-2 yrs', '3-5 yrs', '6-10 yrs', '10+ yrs']
    )

    # Binary attrition flag for calculations
    df_clean['AttritionFlag'] = (df_clean['Attrition'] == 'Yes').astype(int)

    print("✅ Derived features created: AgeGroup, IncomeBand, SatisfactionScore, TenureBand, AttritionFlag")

    # ── 6. Encode binary categorical columns ──────────────────────────
    # Keep original columns; add _Enc suffix for model use
    df_clean['Attrition_Enc'] = df_clean['AttritionFlag']  # 1=Yes, 0=No
    df_clean['OverTime_Enc'] = (df_clean['OverTime'] == 'Yes').astype(int)
    df_clean['Gender_Enc'] = (df_clean['Gender'] == 'Male').astype(int)
    print("✅ Binary encodings created: Attrition_Enc, OverTime_Enc, Gender_Enc")

    print(f"\n✅ Cleaning complete. Final shape: {df_clean.shape}")
    return df_clean


def detect_outliers(df: pd.DataFrame, columns: list = None) -> dict:
    """
    Detect outliers using the IQR (Interquartile Range) method.
    
    Args:
        df: Cleaned DataFrame
        columns: List of columns to check; defaults to key numeric columns
        
    Returns:
        Dictionary with outlier counts per column
    """
    if columns is None:
        columns = ['MonthlyIncome', 'Age', 'TotalWorkingYears',
                   'YearsAtCompany', 'DailyRate', 'HourlyRate']
        columns = [c for c in columns if c in df.columns]

    print("\n" + "="*60)
    print("📦 OUTLIER DETECTION (IQR Method)")
    print("="*60)

    outlier_report = {}
    for col in columns:
        series = df[col].dropna().astype(float)
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = ((series < lower) | (series > upper)).sum()
        outlier_report[col] = {
            'count': int(outliers),
            'lower_bound': round(lower, 2),
            'upper_bound': round(upper, 2),
            'pct': round(outliers / len(series) * 100, 2)
        }
        print(f"  {col:30s}: {outliers:4d} outliers ({outlier_report[col]['pct']}%)")

    # Note: We do NOT remove salary outliers as they are legitimate
    print("\n  ℹ️  Outliers retained — HR data naturally contains high earners.")
    return outlier_report


def save_clean_dataset(df: pd.DataFrame, output_path: str) -> None:
    """
    Save the cleaned dataset to a CSV file.
    
    Args:
        df: Cleaned DataFrame
        output_path: Output file path
    """
    df.to_csv(output_path, index=False)
    print(f"\n💾 Clean dataset saved to: {output_path}")


def run_full_pipeline(raw_path: str = 'data/WA_Fn-UseC_-HR-Employee-Attrition.csv',
                      clean_path: str = 'data/hr_clean.csv') -> pd.DataFrame:
    """
    Run the complete data cleaning pipeline.
    
    Args:
        raw_path: Path to raw dataset
        clean_path: Path to save cleaned dataset
        
    Returns:
        Cleaned DataFrame
    """
    print("\n🚀 Starting HR Analytics Data Pipeline\n")

    # Load
    df_raw = load_dataset(raw_path)

    # Inspect
    inspect_dataset(df_raw)

    # Clean
    df_clean = clean_dataset(df_raw)

    # Outliers
    detect_outliers(df_clean)

    # Save
    os.makedirs(os.path.dirname(clean_path), exist_ok=True)
    save_clean_dataset(df_clean, clean_path)

    print("\n✅ Pipeline complete!\n")
    return df_clean


if __name__ == "__main__":
    df = run_full_pipeline()
    print(df.head())
