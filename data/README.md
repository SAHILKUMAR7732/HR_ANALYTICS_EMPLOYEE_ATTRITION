# Dataset Instructions

## IBM HR Analytics Employee Attrition & Performance Dataset

This dataset is publicly available on Kaggle:

**Source:** [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)

**Direct URL:** https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

## How to Download

### Option 1: Kaggle Website (Recommended for Beginners)
1. Create a free account at [kaggle.com](https://www.kaggle.com)
2. Navigate to the dataset URL above
3. Click the **Download** button
4. Extract the ZIP file
5. Place `WA_Fn-UseC_-HR-Employee-Attrition.csv` in this `data/` folder

### Option 2: Kaggle API (Command Line)
```bash
# Install Kaggle API
pip install kaggle

# Configure API credentials (download kaggle.json from your Kaggle account)
# Place kaggle.json in ~/.kaggle/ (Linux/Mac) or C:\Users\<username>\.kaggle\ (Windows)

# Download dataset
kaggle datasets download -d pavansubhasht/ibm-hr-analytics-attrition-dataset
unzip ibm-hr-analytics-attrition-dataset.zip -d data/
```

### Option 3: Auto-Download Script
Run the provided setup script:
```bash
python setup_data.py
```

## Dataset Description

| Field | Description |
|-------|-------------|
| Age | Employee age |
| Attrition | Whether employee left (Yes/No) |
| BusinessTravel | Frequency of business travel |
| DailyRate | Daily rate |
| Department | Department name |
| DistanceFromHome | Distance from home in km |
| Education | Education level (1-5) |
| EducationField | Field of education |
| EmployeeCount | Always 1 |
| EmployeeNumber | Unique ID |
| EnvironmentSatisfaction | Environment satisfaction (1-4) |
| Gender | Male/Female |
| HourlyRate | Hourly rate |
| JobInvolvement | Job involvement (1-4) |
| JobLevel | Job level (1-5) |
| JobRole | Job role title |
| JobSatisfaction | Job satisfaction (1-4) |
| MaritalStatus | Marital status |
| MonthlyIncome | Monthly income |
| MonthlyRate | Monthly rate |
| NumCompaniesWorked | Number of previous companies |
| Over18 | Always Y |
| OverTime | Whether employee works overtime (Yes/No) |
| PercentSalaryHike | Percent salary hike |
| PerformanceRating | Performance rating (1-4) |
| RelationshipSatisfaction | Relationship satisfaction (1-4) |
| StandardHours | Always 80 |
| StockOptionLevel | Stock option level (0-3) |
| TotalWorkingYears | Total working years |
| TrainingTimesLastYear | Training times in last year |
| WorkLifeBalance | Work-life balance (1-4) |
| YearsAtCompany | Years at company |
| YearsInCurrentRole | Years in current role |
| YearsSinceLastPromotion | Years since last promotion |
| YearsWithCurrManager | Years with current manager |

## License
The dataset is provided by IBM and made available on Kaggle for educational purposes.

**Note:** A synthetic fallback dataset is generated automatically if the real dataset is not found. The app clearly labels when synthetic data is in use.
