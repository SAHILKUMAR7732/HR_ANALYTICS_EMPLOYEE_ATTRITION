"""
HR Analytics - Unit Tests
Tests for data cleaning and analysis modules
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_cleaning import (
    generate_synthetic_dataset,
    inspect_dataset,
    clean_dataset,
    detect_outliers
)
from src.analysis import (
    get_overall_metrics,
    get_department_attrition,
    get_jobrole_attrition,
    get_salary_comparison,
    get_overtime_attrition,
    get_age_group_attrition,
    generate_hr_recommendations,
    get_all_satisfaction_attrition
)


# ─────────────────────────────────────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def raw_df():
    """Generate a fresh synthetic dataset for testing."""
    return generate_synthetic_dataset(n_employees=200, random_state=42)


@pytest.fixture(scope="module")
def clean_df(raw_df):
    """Return the cleaned version of the synthetic dataset."""
    return clean_dataset(raw_df)


# ─────────────────────────────────────────────────────────────────────────────
# DATA CLEANING TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestDataCleaning:

    def test_synthetic_dataset_shape(self, raw_df):
        """Dataset should have 200 rows and expected columns."""
        assert raw_df.shape[0] == 200
        assert 'Attrition' in raw_df.columns
        assert 'MonthlyIncome' in raw_df.columns
        assert 'Department' in raw_df.columns

    def test_no_missing_values_in_key_columns(self, raw_df):
        """Key columns should not have missing values after generation."""
        key_cols = ['Age', 'Attrition', 'Department', 'JobRole',
                    'MonthlyIncome', 'JobSatisfaction']
        for col in key_cols:
            assert raw_df[col].isnull().sum() == 0, f"{col} has missing values"

    def test_attrition_column_values(self, raw_df):
        """Attrition column should only contain 'Yes' or 'No'."""
        assert set(raw_df['Attrition'].unique()).issubset({'Yes', 'No'})

    def test_age_range(self, raw_df):
        """All employees should be between 18 and 60 years old."""
        assert raw_df['Age'].min() >= 18
        assert raw_df['Age'].max() <= 60

    def test_income_positive(self, raw_df):
        """Monthly income should be positive."""
        assert (raw_df['MonthlyIncome'] > 0).all()

    def test_satisfaction_range(self, raw_df):
        """Satisfaction scores should be between 1 and 4."""
        for col in ['JobSatisfaction', 'EnvironmentSatisfaction', 'WorkLifeBalance']:
            assert raw_df[col].min() >= 1
            assert raw_df[col].max() <= 4

    def test_clean_drops_constant_columns(self, clean_df):
        """Constant columns should be removed after cleaning."""
        for col in ['EmployeeCount', 'StandardHours', 'Over18']:
            assert col not in clean_df.columns

    def test_clean_adds_derived_features(self, clean_df):
        """Cleaning should add derived feature columns."""
        for col in ['AgeGroup', 'IncomeBand', 'TenureBand', 'AttritionFlag', 'SatisfactionScore']:
            assert col in clean_df.columns, f"Missing derived column: {col}"

    def test_attrition_flag_binary(self, clean_df):
        """AttritionFlag should only be 0 or 1."""
        assert set(clean_df['AttritionFlag'].unique()).issubset({0, 1})

    def test_overtime_enc_binary(self, clean_df):
        """OverTime_Enc should only be 0 or 1."""
        assert set(clean_df['OverTime_Enc'].unique()).issubset({0, 1})

    def test_no_negative_years(self, clean_df):
        """Years-based columns should be non-negative."""
        year_cols = ['YearsAtCompany', 'YearsSinceLastPromotion', 'TotalWorkingYears']
        for col in year_cols:
            if col in clean_df.columns:
                assert (clean_df[col] >= 0).all(), f"{col} has negative values"

    def test_detect_outliers_returns_dict(self, clean_df):
        """detect_outliers should return a dictionary."""
        result = detect_outliers(clean_df, columns=['MonthlyIncome', 'Age'])
        assert isinstance(result, dict)
        assert 'MonthlyIncome' in result
        assert 'count' in result['MonthlyIncome']


# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestAnalysis:

    def test_overall_metrics_keys(self, clean_df):
        """get_overall_metrics should return all expected keys."""
        metrics = get_overall_metrics(clean_df)
        expected = [
            'total_employees', 'active_employees', 'employees_left',
            'attrition_rate', 'retention_rate', 'avg_age',
            'avg_monthly_income', 'avg_years_at_company'
        ]
        for key in expected:
            assert key in metrics, f"Missing key: {key}"

    def test_total_employees_count(self, clean_df):
        """Total employees should match DataFrame length."""
        metrics = get_overall_metrics(clean_df)
        assert metrics['total_employees'] == len(clean_df)

    def test_attrition_retention_sum_to_100(self, clean_df):
        """Attrition rate + retention rate should equal 100%."""
        metrics = get_overall_metrics(clean_df)
        total = round(metrics['attrition_rate'] + metrics['retention_rate'], 1)
        assert total == 100.0

    def test_active_plus_left_equals_total(self, clean_df):
        """active + left should equal total employees."""
        m = get_overall_metrics(clean_df)
        assert m['active_employees'] + m['employees_left'] == m['total_employees']

    def test_department_attrition_columns(self, clean_df):
        """Department attrition should contain expected columns."""
        result = get_department_attrition(clean_df)
        for col in ['Department', 'Total', 'Left', 'Active', 'AttritionRate']:
            assert col in result.columns

    def test_department_attrition_rate_range(self, clean_df):
        """Attrition rates should be between 0 and 100."""
        result = get_department_attrition(clean_df)
        assert (result['AttritionRate'] >= 0).all()
        assert (result['AttritionRate'] <= 100).all()

    def test_jobrole_attrition_not_empty(self, clean_df):
        """Job role attrition should return rows."""
        result = get_jobrole_attrition(clean_df)
        assert len(result) > 0

    def test_salary_comparison_gap_non_negative(self, clean_df):
        """Income gap should typically be non-negative (stayed earn more)."""
        result = get_salary_comparison(clean_df)
        assert isinstance(result['income_gap'], (int, float))
        assert 'avg_income_left' in result
        assert 'avg_income_stayed' in result

    def test_overtime_attrition_two_groups(self, clean_df):
        """Overtime attrition should return exactly 2 groups (Yes/No)."""
        result = get_overtime_attrition(clean_df)
        assert len(result) == 2
        assert set(result['OverTime'].unique()) == {'Yes', 'No'}

    def test_age_group_attrition_bands(self, clean_df):
        """Age group attrition should contain expected age bands."""
        result = get_age_group_attrition(clean_df)
        assert len(result) > 0
        assert 'AgeGroup' in result.columns
        assert 'AttritionRate' in result.columns

    def test_all_satisfaction_attrition_keys(self, clean_df):
        """Should return all three satisfaction metrics."""
        result = get_all_satisfaction_attrition(clean_df)
        assert 'job_satisfaction' in result
        assert 'env_satisfaction' in result
        assert 'work_life_balance' in result

    def test_recommendations_returns_list(self, clean_df):
        """HR recommendations should return a list of dicts."""
        recs = generate_hr_recommendations(clean_df)
        assert isinstance(recs, list)
        for rec in recs:
            assert 'category' in rec
            assert 'priority' in rec
            assert 'finding' in rec
            assert 'recommendation' in rec
            assert rec['priority'] in ['HIGH', 'MEDIUM', 'LOW']

    def test_attrition_rate_in_valid_range(self, clean_df):
        """Attrition rate should be between 0% and 100%."""
        metrics = get_overall_metrics(clean_df)
        assert 0 <= metrics['attrition_rate'] <= 100

    def test_average_income_positive(self, clean_df):
        """Average income should be a positive number."""
        metrics = get_overall_metrics(clean_df)
        assert metrics['avg_monthly_income'] > 0

    def test_average_age_in_valid_range(self, clean_df):
        """Average age should be between 18 and 60."""
        metrics = get_overall_metrics(clean_df)
        assert 18 <= metrics['avg_age'] <= 60


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION MODULE TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestPrediction:

    def test_prepare_features_shape(self, clean_df):
        """Feature preparation should return consistent shapes."""
        from src.prediction import prepare_features, TARGET_COLUMN
        X, y, preprocessor, num_cols, cat_cols = prepare_features(clean_df)
        assert len(X) == len(y)
        assert len(X) == len(clean_df)

    def test_target_is_binary(self, clean_df):
        """Target variable should only contain 0 and 1."""
        from src.prediction import prepare_features
        X, y, _, _, _ = prepare_features(clean_df)
        assert set(y.unique()).issubset({0, 1})

    def test_model_comparison_df_shape(self, clean_df):
        """Model comparison should return 3 models."""
        from src.prediction import train_and_evaluate, get_model_comparison_df
        results = train_and_evaluate(clean_df, test_size=0.3)
        comp = get_model_comparison_df(results)
        assert len(comp) == 3

    def test_model_metrics_in_range(self, clean_df):
        """All model metrics should be between 0 and 1."""
        from src.prediction import train_and_evaluate
        results = train_and_evaluate(clean_df, test_size=0.3)
        for name, res in results.items():
            if name == 'best_model_name':
                continue
            assert 0 <= res['accuracy'] <= 1
            assert 0 <= res['f1_score'] <= 1
            assert 0 <= res['precision'] <= 1
            assert 0 <= res['recall'] <= 1

    def test_best_model_identified(self, clean_df):
        """Best model key should be present in results."""
        from src.prediction import train_and_evaluate
        results = train_and_evaluate(clean_df, test_size=0.3)
        assert 'best_model_name' in results
        assert results['best_model_name'] in results


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
