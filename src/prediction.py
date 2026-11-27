"""
HR Analytics - Employee Attrition Analysis
Predictive Modeling Module

Author: SAHIL KUMAR
Description: Trains and evaluates machine learning models to predict
             employee attrition risk. Clearly distinguished from historical
             analysis — predictions are risk indicators, not confirmed outcomes.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

FEATURE_COLUMNS = [
    # Demographics
    'Age', 'Gender', 'MaritalStatus', 'EducationField',
    # Work factors
    'Department', 'JobRole', 'JobLevel', 'BusinessTravel',
    'OverTime', 'DistanceFromHome',
    # Compensation
    'MonthlyIncome', 'PercentSalaryHike', 'StockOptionLevel',
    # Satisfaction
    'JobSatisfaction', 'EnvironmentSatisfaction',
    'WorkLifeBalance', 'RelationshipSatisfaction', 'JobInvolvement',
    # Experience
    'YearsAtCompany', 'YearsInCurrentRole',
    'YearsSinceLastPromotion', 'YearsWithCurrManager',
    'TotalWorkingYears', 'NumCompaniesWorked',
    # Performance
    'PerformanceRating', 'TrainingTimesLastYear',
]

TARGET_COLUMN = 'AttritionFlag'


def prepare_features(df: pd.DataFrame) -> tuple:
    """
    Prepare feature matrix X and target vector y for modeling.
    
    - Selects relevant features (avoids data leakage)
    - Encodes categorical variables
    - Returns arrays ready for sklearn
    
    Args:
        df: Cleaned DataFrame with AttritionFlag column
        
    Returns:
        (X, y, feature_names, preprocessor)
    """
    available_features = [c for c in FEATURE_COLUMNS if c in df.columns]

    X_raw = df[available_features].copy()
    y = df[TARGET_COLUMN].astype(int)

    # Identify categorical and numeric columns
    cat_cols = X_raw.select_dtypes(include=['object', 'category']).columns.tolist()
    num_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()

    # Build preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
        ],
        remainder='drop'
    )

    return X_raw, y, preprocessor, num_cols, cat_cols


def build_models() -> dict:
    """
    Define the three classification models for comparison.
    
    Returns:
        Dictionary of model name → sklearn estimator
    """
    return {
        'Logistic Regression': LogisticRegression(
            max_iter=1000,
            class_weight='balanced',  # handles class imbalance
            random_state=42,
            C=0.1
        ),
        'Decision Tree': DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=20,
            class_weight='balanced',
            random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=10,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
    }


def train_and_evaluate(df: pd.DataFrame, test_size: float = 0.2) -> dict:
    """
    Train all models and evaluate performance.
    
    Uses:
    - Stratified train/test split (preserves attrition ratio)
    - class_weight='balanced' for class imbalance
    - Accuracy, Precision, Recall, F1, ROC-AUC metrics
    - 5-fold cross-validation for robust evaluation
    
    Args:
        df: Cleaned DataFrame
        test_size: Fraction of data for testing (default 20%)
        
    Returns:
        Dictionary of results for each model
    """
    print("\n" + "="*60)
    print("🤖 PREDICTIVE ANALYTICS — ATTRITION RISK MODEL")
    print("="*60)
    print("⚠️  DISCLAIMER: These predictions indicate RISK LEVELS only.")
    print("   They are NOT confirmed outcomes. Use for proactive HR planning.\n")

    X_raw, y, preprocessor, num_cols, cat_cols = prepare_features(df)

    # Stratified split — ensures equal attrition ratio in train/test
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y,
        test_size=test_size,
        stratify=y,
        random_state=42
    )

    models = build_models()
    results = {}

    for name, clf in models.items():
        print(f"\n🔄 Training: {name}")

        # Build pipeline with preprocessing
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])

        # Fit
        pipeline.fit(X_train_raw, y_train)

        # Predict
        y_pred = pipeline.predict(X_test_raw)
        y_prob = None
        try:
            y_prob = pipeline.predict_proba(X_test_raw)[:, 1]
        except AttributeError:
            pass

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob) if y_prob is not None else None

        # Cross-validation F1
        cv_scores = cross_val_score(
            pipeline, X_raw, y,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring='f1'
        )

        print(f"   Accuracy : {acc:.3f}")
        print(f"   Precision: {prec:.3f}")
        print(f"   Recall   : {rec:.3f}")
        print(f"   F1-Score : {f1:.3f}")
        if auc:
            print(f"   ROC-AUC  : {auc:.3f}")
        print(f"   CV F1    : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

        results[name] = {
            'pipeline': pipeline,
            'accuracy': round(acc, 4),
            'precision': round(prec, 4),
            'recall': round(rec, 4),
            'f1_score': round(f1, 4),
            'roc_auc': round(auc, 4) if auc else None,
            'cv_f1_mean': round(cv_scores.mean(), 4),
            'cv_f1_std': round(cv_scores.std(), 4),
            'confusion_matrix': cm,
            'y_test': y_test,
            'y_pred': y_pred,
            'y_prob': y_prob
        }

    # Identify best model by F1
    best_name = max(results, key=lambda k: results[k]['f1_score'])
    print(f"\n🏆 Best Model: {best_name} (F1={results[best_name]['f1_score']:.3f})")
    results['best_model_name'] = best_name

    return results


def get_feature_importance(results: dict, df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract and return feature importances from the Random Forest model.
    
    Args:
        results: Output from train_and_evaluate()
        df: Cleaned DataFrame (for feature names)
        
    Returns:
        DataFrame with feature names and importance scores
    """
    rf_key = 'Random Forest'
    if rf_key not in results:
        return pd.DataFrame()

    pipeline = results[rf_key]['pipeline']
    clf = pipeline.named_steps['classifier']
    preprocessor = pipeline.named_steps['preprocessor']

    # Reconstruct feature names after preprocessing
    try:
        num_features = preprocessor.transformers_[0][2]
        cat_features = preprocessor.transformers_[1][1].get_feature_names_out(
            preprocessor.transformers_[1][2]
        ).tolist()
        all_features = list(num_features) + cat_features
        importances = clf.feature_importances_

        fi_df = pd.DataFrame({
            'Feature': all_features[:len(importances)],
            'Importance': importances
        }).sort_values('Importance', ascending=False).head(20)
        return fi_df.reset_index(drop=True)
    except Exception:
        return pd.DataFrame({'Feature': ['N/A'], 'Importance': [0]})


def predict_attrition_risk(pipeline, new_data: pd.DataFrame) -> pd.DataFrame:
    """
    Score new employee records for attrition risk.
    
    Returns a DataFrame with risk probability and risk label.
    
    ⚠️ Note: These are risk indicators for HR planning — not guaranteed outcomes.
    
    Args:
        pipeline: Trained sklearn Pipeline
        new_data: DataFrame with same columns as training data
        
    Returns:
        DataFrame with RiskScore and RiskLabel columns
    """
    available = [c for c in FEATURE_COLUMNS if c in new_data.columns]
    X = new_data[available]

    prob = pipeline.predict_proba(X)[:, 1]
    result = new_data.copy()
    result['AttritionRiskScore'] = (prob * 100).round(1)
    result['RiskLabel'] = pd.cut(
        prob,
        bins=[-0.001, 0.30, 0.60, 1.001],
        labels=['Low Risk', 'Medium Risk', 'High Risk']
    )
    return result


def get_model_comparison_df(results: dict) -> pd.DataFrame:
    """
    Returns a tidy DataFrame comparing all model metrics.
    """
    rows = []
    for name, res in results.items():
        if name == 'best_model_name':
            continue
        rows.append({
            'Model': name,
            'Accuracy': res['accuracy'],
            'Precision': res['precision'],
            'Recall': res['recall'],
            'F1-Score': res['f1_score'],
            'ROC-AUC': res['roc_auc'] if res['roc_auc'] else 'N/A',
            'CV F1 Mean': res['cv_f1_mean'],
            'CV F1 Std': res['cv_f1_std']
        })
    return pd.DataFrame(rows).set_index('Model')


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    from src.data_cleaning import run_full_pipeline

    df = run_full_pipeline()
    results = train_and_evaluate(df)

    print("\n📊 MODEL COMPARISON:")
    print(get_model_comparison_df(results))

    fi = get_feature_importance(results, df)
    print(f"\n🔑 TOP 10 FEATURE IMPORTANCES (Random Forest):")
    print(fi.head(10))
