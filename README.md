# HR Analytics – Employee Attrition Analysis & Retention Strategy

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.17%2B-3F4F75?style=flat-square&logo=plotly&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

**An interactive, professional-grade HR Analytics Dashboard for analyzing employee attrition patterns and developing data-driven retention strategies.**

[🚀 Live Demo](#deployment) · [📊 Features](#features) · [🛠️ Installation](#installation) · [📖 Documentation](#project-structure)

**Author: SAHIL KUMAR**

</div>

---

## 📌 Project Overview

This project demonstrates how **data analytics solves real-world Human Resource Management challenges**. Using the IBM HR Analytics Employee Attrition & Performance dataset, the dashboard:

- Identifies the **root causes of employee turnover**
- Quantifies the **impact of satisfaction, compensation, and workload** on attrition
- Surfaces **high-risk employee segments** before they quit
- Delivers **actionable, evidence-based HR recommendations**
- Provides an **optional ML-powered attrition risk model**

> **Target Audience:** HR Managers, People Analytics Teams, HR Business Partners, Business Leaders

---

## 🎯 Business Problem

Employee attrition is one of the most costly challenges for any organization. Replacing an employee costs **50–200% of their annual salary** when factoring in recruitment, onboarding, and lost productivity. Yet most organizations react to attrition instead of predicting and preventing it.

This dashboard transforms raw HR data into a **strategic retention intelligence tool**.

---

## ✨ Features

### 📊 Dashboard Pages

| Page | Description |
|------|-------------|
| **HR Overview** | Executive KPI cards, attrition overview, department analysis, demographic breakdown |
| **Employee Satisfaction** | Job satisfaction, work-life balance, environment satisfaction vs attrition |
| **Salary & Performance** | Compensation comparison, income by role, performance ratings |
| **Retention Strategy** | High-risk segments, correlation analysis, data-driven HR recommendations |
| **Data Explorer** | Interactive filtering, record browsing, CSV export |
| **Predictive Analytics** | ML models (Logistic Regression, Decision Tree, Random Forest) with feature importance |

### 🤖 Predictive Analytics

- Three ML classifiers compared side-by-side
- Handles class imbalance with `class_weight='balanced'`
- Stratified train/test split (no data leakage)
- Confusion matrix, ROC-AUC, F1-score evaluation
- Feature importance visualization (Random Forest)

---

## 📁 Project Structure

```
HR-Analytics-Employee-Attrition/
│
├── app.py                      ← Main Streamlit dashboard
├── requirements.txt            ← Python dependencies
├── setup_data.py               ← Dataset download helper
├── README.md
├── .gitignore
├── LICENSE
│
├── data/
│   └── README.md               ← Dataset download instructions
│                                 (Place CSV here: WA_Fn-UseC_-HR-Employee-Attrition.csv)
│
├── notebooks/
│   └── exploratory_analysis.ipynb   ← Detailed EDA notebook
│
├── src/
│   ├── data_cleaning.py        ← Data preprocessing pipeline
│   ├── analysis.py             ← EDA and statistical analysis
│   └── prediction.py          ← ML models and evaluation
│
├── assets/
│   └── dashboard_preview.png   ← Screenshots (add after deployment)
│
└── tests/
    └── test_analysis.py        ← Unit tests (pytest)
```

---

## 🗂️ Dataset

**IBM HR Analytics Employee Attrition & Performance**

| Attribute | Value |
|-----------|-------|
| Source | [Kaggle – IBM HR Analytics](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) |
| Rows | 1,470 employee records |
| Columns | 35 features |
| Target | `Attrition` (Yes / No) |
| License | Public / Educational use |

### Key Features in Dataset

- **Demographics:** Age, Gender, MaritalStatus, EducationField
- **Job Details:** Department, JobRole, JobLevel, BusinessTravel
- **Compensation:** MonthlyIncome, PercentSalaryHike, StockOptionLevel
- **Satisfaction:** JobSatisfaction, EnvironmentSatisfaction, WorkLifeBalance
- **Experience:** YearsAtCompany, YearsSinceLastPromotion, TotalWorkingYears
- **Target:** Attrition (Yes/No)

> **Note:** If the dataset is not found locally, the app automatically generates a synthetic dataset for demonstration. The dashboard clearly indicates when synthetic data is in use.

---

## 🛠️ Installation

### Prerequisites

- Python 3.9 or higher
- pip

### Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/SAHILKUMAR7732/HR_ANALYTICS_EMPLOYEE_ATTRITION.git
cd HR_ANALYTICS_EMPLOYEE_ATTRITION

# 2. Create a virtual environment (recommended)
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Download the real dataset
python setup_data.py

# 5. Run the dashboard
streamlit run app.py
```

The dashboard opens automatically at **http://localhost:8501**

---

## 📊 Dataset Setup

### Option A: Manual Download (Recommended)
1. Visit [Kaggle Dataset Page](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
2. Download and extract the ZIP
3. Place `WA_Fn-UseC_-HR-Employee-Attrition.csv` in the `data/` folder

### Option B: Kaggle API
```bash
pip install kaggle
# Configure kaggle.json (see Kaggle API docs)
python setup_data.py --kaggle
```

### Option C: Demo Mode (No download needed)
The app works immediately with a synthetic dataset if no CSV is found. All findings are labeled as synthetic.

---

## 🧪 Running Tests

```bash
# Install pytest
pip install pytest

# Run all tests
pytest tests/ -v

# Run with coverage
pip install pytest-cov
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## 🔍 Key Analytical Findings

> *Note: Findings below are based on the IBM HR dataset patterns. If using synthetic data, findings will differ.*

| Finding | Insight |
|---------|---------|
| **Overall Attrition Rate** | ~16% — above typical industry benchmark of 10-12% |
| **Overtime Impact** | Employees working overtime have ~31% attrition vs ~10% for non-overtime |
| **Income Gap** | Employees who left earned ~$1,200/month less than those who stayed |
| **Early Attrition** | Employees with <2 years tenure show highest attrition rates |
| **Satisfaction Effect** | Low job satisfaction (Level 1) correlates with 22%+ attrition |
| **Promotion Stagnation** | Employees with 4+ years since promotion show elevated attrition |
| **Age Group** | 18-25 age group has the highest attrition rate (~35%) |
| **Travel Fatigue** | Frequent travelers have 24.9% attrition vs 8% for non-travelers |

---

## 💡 HR Recommendations

| Priority | Area | Recommendation |
|----------|------|----------------|
| 🔴 HIGH | Workload | Implement overtime caps, flexible working, compensatory time-off |
| 🔴 HIGH | Compensation | Conduct compensation benchmarking; introduce pay equity reviews |
| 🔴 HIGH | Early Career | Strengthen onboarding with 90-day integration plan + buddy system |
| 🟡 MEDIUM | Career Growth | Create transparent promotion frameworks; Annual IDPs |
| 🟡 MEDIUM | Engagement | Launch quarterly pulse surveys; implement recognition programs |
| 🟡 MEDIUM | Young Talent | Graduate rotational programs, mentoring, skill-building |
| 🟢 LOW | Travel Policy | Review travel frequencies; expand virtual collaboration |

---

## 🚀 Deployment

### Streamlit Community Cloud (Free)

1. Push the project to your GitHub repository
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account
4. Select the repository and set:
   - **Main file path:** `app.py`
   - **Python version:** 3.9+
5. Click **Deploy**

> ⚠️ **Data on Cloud:** Do NOT commit the CSV dataset. The app uses synthetic data automatically when the file is not found — perfect for public demos.

### Local Docker Deployment

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```bash
docker build -t hr-analytics .
docker run -p 8501:8501 hr-analytics
```

---

## 🛠️ Technology Stack

| Technology | Purpose |
|------------|---------|
| **Python 3.9+** | Core programming language |
| **Pandas** | Data cleaning and manipulation |
| **NumPy** | Numerical computations |
| **Plotly** | Interactive charts and visualizations |
| **Streamlit** | Web dashboard framework |
| **scikit-learn** | Machine learning models |
| **Matplotlib / Seaborn** | Statistical plots (EDA notebook) |

---

## 📈 Future Improvements

- [ ] Real-time data ingestion from HRIS systems (SAP, Workday, BambooHR)
- [ ] Natural Language Processing on exit interview comments
- [ ] Advanced ML models (XGBoost, LightGBM, Neural Networks)
- [ ] Individual employee risk scoring with HR action workflow
- [ ] Multi-year trend analysis and cohort tracking
- [ ] Integration with LinkedIn Market Insights for external benchmarking
- [ ] Automated weekly email reports for HR leadership
- [ ] A/B testing framework for retention intervention effectiveness

---

## 👤 Author

**SAHIL KUMAR**

This project was built as a comprehensive People Analytics portfolio piece, suitable for:
- MBA campus placements in HR Analytics, People Analytics, HR Operations
- Data Analyst roles in HR-tech companies
- Portfolio demonstration of end-to-end analytics skills

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

The IBM HR Analytics dataset is sourced from Kaggle and is used for educational purposes.

---

## 🙏 Acknowledgements

- **IBM** for providing the HR Analytics dataset
- **Kaggle** for hosting the dataset
- **Streamlit** team for the excellent dashboard framework
- **Plotly** for interactive visualization library

---

<div align="center">

⭐ **If this project helped you, please give it a star on GitHub!** ⭐

Made with ❤️ for HR Analytics

</div>
