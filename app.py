"""
HR Analytics Dashboard - Main Application
Employee Attrition Analysis & Retention Strategy

Author: SAHIL KUMAR
Technology: Streamlit + Plotly + Pandas
Version: 1.0.0

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# PATH SETUP
# ─────────────────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_cleaning import load_dataset, clean_dataset
from src.analysis import (
    get_overall_metrics, get_department_attrition, get_jobrole_attrition,
    get_all_satisfaction_attrition, get_salary_comparison, get_salary_by_jobrole,
    get_income_band_attrition, get_age_group_attrition, get_tenure_attrition,
    get_overtime_attrition, get_promotion_attrition, get_gender_attrition,
    get_marital_attrition, get_travel_attrition, get_performance_attrition,
    get_performance_distribution, generate_hr_recommendations,
    identify_high_risk_segments
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HR Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# COLOUR PALETTE  (Corporate Blue / Red / Green / Grey)
# ─────────────────────────────────────────────────────────────────────────────
COLORS = {
    'primary':   '#1E3A5F',
    'secondary': '#2E86AB',
    'accent':    '#F18F01',
    'danger':    '#E84855',
    'success':   '#3BB273',
    'warning':   '#F9A825',
    'light':     '#F5F7FA',
    'muted':     '#7F8C8D',
    'attrition': ['#3BB273', '#E84855'],   # Stayed=green, Left=red
    'seq_blue':  px.colors.sequential.Blues,
    'seq_red':   px.colors.sequential.Reds,
    'dept':      ['#1E3A5F', '#2E86AB', '#F18F01', '#E84855', '#3BB273',
                  '#9B59B6', '#E67E22', '#1ABC9C'],
}

PLOTLY_TEMPLATE = "plotly_white"


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
def inject_css():
    st.markdown("""
    <style>
    /* ── fonts & body ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── main background ── */
    .stApp { background-color: #F5F7FA; }

    /* ── sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1E3A5F 0%, #2E86AB 100%);
    }
    section[data-testid="stSidebar"] * { color: white !important; }
    section[data-testid="stSidebar"] .stRadio > div > label { color: white !important; }

    /* ── KPI cards ── */
    .kpi-card {
        background: white;
        border-radius: 12px;
        padding: 20px 24px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        border-left: 4px solid #2E86AB;
        margin-bottom: 8px;
    }
    .kpi-card.danger  { border-left-color: #E84855; }
    .kpi-card.success { border-left-color: #3BB273; }
    .kpi-card.warning { border-left-color: #F9A825; }
    .kpi-card.accent  { border-left-color: #F18F01; }

    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #7F8C8D;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 700;
        color: #1E3A5F;
        line-height: 1.1;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #95A5A6;
        margin-top: 4px;
    }

    /* ── section titles ── */
    .section-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #1E3A5F;
        padding: 12px 0 6px 0;
        border-bottom: 2px solid #2E86AB;
        margin-bottom: 16px;
    }

    /* ── page header ── */
    .page-header {
        background: linear-gradient(135deg, #1E3A5F 0%, #2E86AB 100%);
        color: white;
        padding: 20px 28px;
        border-radius: 12px;
        margin-bottom: 24px;
    }
    .page-header h1 { margin: 0; font-size: 1.6rem; font-weight: 700; }
    .page-header p  { margin: 4px 0 0; opacity: 0.85; font-size: 0.9rem; }

    /* ── synthetic data banner ── */
    .synthetic-banner {
        background: #FFF3CD;
        border: 1px solid #FFEEBA;
        border-radius: 8px;
        padding: 10px 16px;
        margin-bottom: 16px;
        font-size: 0.85rem;
        color: #856404;
    }

    /* ── recommendation cards ── */
    .rec-card {
        background: white;
        border-radius: 10px;
        padding: 16px 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.07);
        margin-bottom: 12px;
        border-left: 5px solid #2E86AB;
    }
    .rec-card.HIGH   { border-left-color: #E84855; }
    .rec-card.MEDIUM { border-left-color: #F9A825; }
    .rec-card.LOW    { border-left-color: #3BB273; }
    .rec-title { font-size: 1rem; font-weight: 700; color: #1E3A5F; margin-bottom: 6px; }
    .rec-finding { font-size: 0.85rem; color: #555; margin-bottom: 8px; }
    .rec-action  { font-size: 0.88rem; color: #2C3E50; }

    /* ── priority badge ── */
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 700;
        margin-left: 8px;
    }
    .badge-HIGH   { background: #FDECEA; color: #E84855; }
    .badge-MEDIUM { background: #FFF8E1; color: #F9A825; }
    .badge-LOW    { background: #E8F5E9; color: #3BB273; }

    /* ── streamlit overrides ── */
    div[data-testid="stMetric"] { background: white; border-radius: 10px; padding: 12px; }
    .stDataFrame { border-radius: 10px; overflow: hidden; }
    </style>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING  (cached for performance)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading and processing HR data...")
def load_data():
    raw_path = 'data/WA_Fn-UseC_-HR-Employee-Attrition.csv'
    df_raw = load_dataset(raw_path)
    is_synthetic = df_raw.attrs.get('is_synthetic', False)
    df = clean_dataset(df_raw)
    df.attrs['is_synthetic'] = is_synthetic
    return df


# ─────────────────────────────────────────────────────────────────────────────
# HELPER WIDGETS
# ─────────────────────────────────────────────────────────────────────────────
def kpi_card(label: str, value: str, sub: str = "", card_type: str = ""):
    type_cls = f" {card_type}" if card_type else ""
    st.markdown(f"""
    <div class="kpi-card{type_cls}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>""", unsafe_allow_html=True)


def section_title(title: str):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def page_header(title: str, subtitle: str = ""):
    st.markdown(f"""
    <div class="page-header">
        <h1>📊 {title}</h1>
        <p>{subtitle}</p>
    </div>""", unsafe_allow_html=True)


def chart_container(fig, height: int = 400):
    fig.update_layout(
        height=height,
        margin=dict(l=16, r=16, t=36, b=16),
        font=dict(family='Inter', size=12, color='#2C3E50'),
        paper_bgcolor='white',
        plot_bgcolor='white',
        template=PLOTLY_TEMPLATE,
    )
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1: HR OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
def page_overview(df: pd.DataFrame):
    page_header(
        "HR Overview Dashboard",
        "High-level snapshot of workforce composition and attrition metrics"
    )

    metrics = get_overall_metrics(df)

    # ── KPI Row ───────────────────────────────────────────────────────
    section_title("🎯 Key Performance Indicators")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        kpi_card("Total Employees", f"{metrics['total_employees']:,}",
                 "Company Headcount")
    with c2:
        kpi_card("Active Employees", f"{metrics['active_employees']:,}",
                 "Currently employed", "success")
    with c3:
        kpi_card("Employees Left", f"{metrics['employees_left']:,}",
                 "Historical attrition", "danger")
    with c4:
        kpi_card("Attrition Rate", f"{metrics['attrition_rate']}%",
                 "Overall turnover rate", "warning")
    with c5:
        kpi_card("Retention Rate", f"{metrics['retention_rate']}%",
                 "Employees retained", "success")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Secondary KPIs ────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        kpi_card("Average Age", f"{metrics['avg_age']} yrs", "Workforce average")
    with c2:
        kpi_card("Avg Monthly Income",
                 f"${metrics['avg_monthly_income']:,.0f}",
                 "Company-wide average")
    with c3:
        kpi_card("Avg Tenure",
                 f"{metrics['avg_years_at_company']} yrs",
                 "Average years at company")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts Row 1 ─────────────────────────────────────────────────
    section_title("📈 Attrition Overview")
    c1, c2 = st.columns(2)

    with c1:
        # Donut chart – overall attrition
        counts = df['Attrition'].value_counts()
        fig = go.Figure(go.Pie(
            labels=['Active Employees', 'Employees Left'],
            values=[counts.get('No', 0), counts.get('Yes', 0)],
            hole=0.55,
            marker_colors=COLORS['attrition'],
            textinfo='label+percent',
            hovertemplate='%{label}: %{value:,} (%{percent})<extra></extra>'
        ))
        fig.update_layout(
            title='Overall Attrition Distribution',
            annotations=[dict(
                text=f"<b>{metrics['attrition_rate']}%</b><br>Attrition",
                x=0.5, y=0.5, font_size=16, showarrow=False, font_color='#1E3A5F'
            )],
            showlegend=True,
            legend=dict(orientation='h', y=-0.1)
        )
        chart_container(fig, 380)

    with c2:
        # Department employee distribution
        dept_data = get_department_attrition(df)
        fig = px.bar(
            dept_data, x='Department', y='Total',
            color='Department',
            color_discrete_sequence=COLORS['dept'],
            title='Employees by Department',
            text='Total',
            labels={'Total': 'Headcount', 'Department': ''}
        )
        fig.update_traces(textposition='outside')
        fig.update_layout(showlegend=False, xaxis_tickangle=-15)
        chart_container(fig, 380)

    # ── Charts Row 2 ─────────────────────────────────────────────────
    c1, c2 = st.columns(2)

    with c1:
        # Department-wise attrition rate
        dept_data = get_department_attrition(df)
        fig = px.bar(
            dept_data, x='Department', y='AttritionRate',
            color='AttritionRate',
            color_continuous_scale='RdYlGn_r',
            title='Attrition Rate by Department (%)',
            text='AttritionRate',
            labels={'AttritionRate': 'Attrition Rate (%)', 'Department': ''}
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(coloraxis_showscale=False, xaxis_tickangle=-15)
        chart_container(fig, 380)

    with c2:
        # Gender + Marital Status demographics
        gender_data = get_gender_attrition(df)
        marital_data = get_marital_attrition(df)

        fig = make_subplots(
            rows=1, cols=2,
            specs=[[{'type': 'pie'}, {'type': 'pie'}]],
            subplot_titles=('By Gender', 'By Marital Status')
        )
        fig.add_trace(go.Pie(
            labels=gender_data['Gender'],
            values=gender_data['Total'],
            hole=0.4,
            marker_colors=['#2E86AB', '#F18F01'],
            name='Gender'
        ), row=1, col=1)
        fig.add_trace(go.Pie(
            labels=marital_data['MaritalStatus'],
            values=marital_data['Total'],
            hole=0.4,
            marker_colors=COLORS['dept'][:3],
            name='Marital'
        ), row=1, col=2)
        fig.update_layout(title='Employee Demographics', showlegend=True)
        chart_container(fig, 380)

    # ── Age distribution ─────────────────────────────────────────────
    section_title("👥 Workforce Demographics")
    c1, c2 = st.columns(2)

    with c1:
        fig = px.histogram(
            df, x='Age', color='Attrition',
            color_discrete_map={'No': COLORS['success'], 'Yes': COLORS['danger']},
            barmode='overlay', opacity=0.75,
            title='Age Distribution by Attrition Status',
            labels={'Age': 'Employee Age', 'count': 'Number of Employees'},
            nbins=30
        )
        fig.update_layout(legend_title='Attrition')
        chart_container(fig, 350)

    with c2:
        age_data = get_age_group_attrition(df)
        fig = px.bar(
            age_data, x='AgeGroup', y='AttritionRate',
            color='AttritionRate',
            color_continuous_scale='Reds',
            title='Attrition Rate by Age Group (%)',
            text='AttritionRate',
            labels={'AgeGroup': 'Age Group', 'AttritionRate': 'Attrition Rate (%)'}
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(coloraxis_showscale=False)
        chart_container(fig, 350)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2: EMPLOYEE SATISFACTION
# ─────────────────────────────────────────────────────────────────────────────
def page_satisfaction(df: pd.DataFrame):
    page_header(
        "Employee Satisfaction Analysis",
        "Understanding how satisfaction levels correlate with employee attrition"
    )

    sat_data = get_all_satisfaction_attrition(df)
    label_map = {'1-Low': 'Low', '2-Medium': 'Medium', '3-High': 'High', '4-Very High': 'Very High'}

    # ── Satisfaction KPIs ─────────────────────────────────────────────
    section_title("📊 Average Satisfaction Scores")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        avg_js = round(df['JobSatisfaction'].mean(), 2)
        kpi_card("Avg Job Satisfaction", f"{avg_js}/4",
                 "Scale: 1-Low to 4-Very High",
                 "success" if avg_js >= 3 else "warning")
    with c2:
        avg_es = round(df['EnvironmentSatisfaction'].mean(), 2)
        kpi_card("Avg Env Satisfaction", f"{avg_es}/4",
                 "Scale: 1-Low to 4-Very High",
                 "success" if avg_es >= 3 else "warning")
    with c3:
        avg_wlb = round(df['WorkLifeBalance'].mean(), 2)
        kpi_card("Avg Work-Life Balance", f"{avg_wlb}/4",
                 "Scale: 1-Low to 4-Very High",
                 "success" if avg_wlb >= 3 else "warning")
    with c4:
        avg_rs = round(df['RelationshipSatisfaction'].mean(), 2)
        kpi_card("Avg Relationship Sat.", f"{avg_rs}/4",
                 "Scale: 1-Low to 4-Very High",
                 "success" if avg_rs >= 3 else "warning")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Satisfaction vs Attrition Charts ─────────────────────────────
    section_title("📉 Satisfaction Levels vs Attrition Rate")

    def sat_chart(data: pd.DataFrame, x_col: str, title: str, color: str):
        # Grouped bar: Left vs Total
        fig = make_subplots(specs=[[{'secondary_y': True}]])
        fig.add_trace(go.Bar(
            x=data[x_col],
            y=data['Total'],
            name='Total Employees',
            marker_color='#D6DBDF',
            opacity=0.9,
        ))
        fig.add_trace(go.Bar(
            x=data[x_col],
            y=data['Left'],
            name='Employees Left',
            marker_color=COLORS['danger'],
        ))
        fig.add_trace(go.Scatter(
            x=data[x_col],
            y=data['AttritionRate'],
            mode='lines+markers+text',
            name='Attrition Rate (%)',
            text=[f"{v:.1f}%" for v in data['AttritionRate']],
            textposition='top center',
            marker=dict(size=10, color=color),
            line=dict(width=3, color=color),
            yaxis='y2'
        ), secondary_y=True)
        fig.update_layout(
            title=title,
            barmode='overlay',
            xaxis_title=x_col,
            yaxis_title='Number of Employees',
            legend=dict(orientation='h', y=-0.2),
        )
        fig.update_yaxes(title_text='Attrition Rate (%)', secondary_y=True)
        return fig

    c1, c2 = st.columns(2)
    with c1:
        js = sat_data['job_satisfaction']
        fig = sat_chart(js, 'JobSatisfaction', 'Job Satisfaction vs Attrition', COLORS['danger'])
        chart_container(fig, 400)
    with c2:
        es = sat_data['env_satisfaction']
        fig = sat_chart(es, 'EnvironmentSatisfaction',
                        'Environment Satisfaction vs Attrition', COLORS['accent'])
        chart_container(fig, 400)

    c1, c2 = st.columns(2)
    with c1:
        wlb = sat_data['work_life_balance']
        fig = sat_chart(wlb, 'WorkLifeBalance', 'Work-Life Balance vs Attrition', COLORS['secondary'])
        chart_container(fig, 400)
    with c2:
        # Radar / Spider chart showing avg satisfaction by attrition group
        sat_cols = ['JobSatisfaction', 'EnvironmentSatisfaction',
                    'WorkLifeBalance', 'RelationshipSatisfaction']
        available = [c for c in sat_cols if c in df.columns]

        left_avg = df[df['Attrition'] == 'Yes'][available].mean().tolist()
        stayed_avg = df[df['Attrition'] == 'No'][available].mean().tolist()
        cats = [c.replace('Satisfaction', ' Sat.') for c in available]

        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=left_avg + [left_avg[0]],
            theta=cats + [cats[0]],
            fill='toself',
            name='Left',
            line_color=COLORS['danger'],
            fillcolor='rgba(232,72,85,0.15)'
        ))
        fig.add_trace(go.Scatterpolar(
            r=stayed_avg + [stayed_avg[0]],
            theta=cats + [cats[0]],
            fill='toself',
            name='Stayed',
            line_color=COLORS['success'],
            fillcolor='rgba(59,178,115,0.15)'
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[1, 4])),
            title='Satisfaction Profile: Left vs Stayed',
            showlegend=True
        )
        chart_container(fig, 400)

    # ── Overtime impact ───────────────────────────────────────────────
    section_title("⏰ Overtime & Satisfaction")
    c1, c2 = st.columns(2)

    with c1:
        ot_data = get_overtime_attrition(df)
        fig = px.bar(
            ot_data, x='OverTime', y=['Active', 'Left'],
            barmode='group',
            color_discrete_map={'Active': COLORS['success'], 'Left': COLORS['danger']},
            title='Overtime vs Attrition Count',
            labels={'value': 'Employees', 'variable': 'Status'},
            text_auto=True
        )
        chart_container(fig, 350)

    with c2:
        # Job satisfaction heatmap: Overtime × Job Satisfaction
        heat = df.groupby(['OverTime', 'JobSatisfaction'])['AttritionFlag'].mean().reset_index()
        heat['AttritionRate'] = (heat['AttritionFlag'] * 100).round(1)
        heat_pivot = heat.pivot(index='OverTime', columns='JobSatisfaction', values='AttritionRate')
        fig = px.imshow(
            heat_pivot,
            color_continuous_scale='RdYlGn_r',
            title='Attrition Rate: Overtime × Job Satisfaction',
            labels=dict(x='Job Satisfaction Level', y='Overtime', color='Attrition Rate (%)'),
            text_auto=True,
            aspect='auto'
        )
        chart_container(fig, 350)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3: SALARY & PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────
def page_salary_performance(df: pd.DataFrame):
    page_header(
        "Salary & Performance Analysis",
        "Analyzing compensation trends and performance ratings in relation to attrition"
    )

    sal = get_salary_comparison(df)

    # ── Salary KPIs ───────────────────────────────────────────────────
    section_title("💰 Compensation Comparison")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Avg Income (Left)", f"${sal['avg_income_left']:,.0f}",
                 "Monthly average", "danger")
    with c2:
        kpi_card("Avg Income (Stayed)", f"${sal['avg_income_stayed']:,.0f}",
                 "Monthly average", "success")
    with c3:
        kpi_card("Income Gap", f"${sal['income_gap']:,.0f}",
                 "Stayers earn more by", "warning")
    with c4:
        pct_gap = round(sal['income_gap'] / sal['avg_income_left'] * 100, 1)
        kpi_card("Gap Percentage", f"{pct_gap}%",
                 "Relative income difference", "accent")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Salary charts ─────────────────────────────────────────────────
    section_title("📊 Salary Distribution Analysis")
    c1, c2 = st.columns(2)

    with c1:
        # Box plot: income by attrition
        fig = px.box(
            df, x='Attrition', y='MonthlyIncome',
            color='Attrition',
            color_discrete_map={'No': COLORS['success'], 'Yes': COLORS['danger']},
            title='Monthly Income Distribution by Attrition',
            labels={'MonthlyIncome': 'Monthly Income ($)', 'Attrition': 'Attrition Status'},
            points='outliers'
        )
        chart_container(fig, 400)

    with c2:
        # Violin plot
        fig = px.violin(
            df, x='Attrition', y='MonthlyIncome',
            color='Attrition',
            color_discrete_map={'No': COLORS['success'], 'Yes': COLORS['danger']},
            box=True, points='outliers',
            title='Income Density Distribution by Attrition',
            labels={'MonthlyIncome': 'Monthly Income ($)', 'Attrition': ''}
        )
        fig.update_layout(showlegend=False)
        chart_container(fig, 400)

    # ── Job role salary ───────────────────────────────────────────────
    section_title("💼 Salary by Job Role")
    role_sal = get_salary_by_jobrole(df)

    fig = px.bar(
        role_sal, x='AvgIncome', y='JobRole',
        orientation='h',
        color='AvgIncome',
        color_continuous_scale='Blues',
        title='Average Monthly Income by Job Role',
        text=role_sal['AvgIncome'].apply(lambda x: f"${x:,.0f}"),
        labels={'AvgIncome': 'Average Monthly Income ($)', 'JobRole': 'Job Role'}
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(coloraxis_showscale=False, yaxis={'categoryorder': 'total ascending'})
    chart_container(fig, 420)

    # ── Income band attrition ─────────────────────────────────────────
    section_title("💵 Income Bands & Attrition")
    c1, c2 = st.columns(2)

    with c1:
        ib = get_income_band_attrition(df)
        fig = px.bar(
            ib, x='IncomeBand', y='AttritionRate',
            color='AttritionRate',
            color_continuous_scale='Reds',
            title='Attrition Rate by Income Band (%)',
            text='AttritionRate',
            labels={'AttritionRate': 'Attrition Rate (%)', 'IncomeBand': 'Income Band'}
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(coloraxis_showscale=False)
        chart_container(fig, 350)

    with c2:
        # Scatter: age vs income colored by attrition
        fig = px.scatter(
            df.sample(min(500, len(df)), random_state=42),
            x='Age', y='MonthlyIncome',
            color='Attrition',
            color_discrete_map={'No': COLORS['success'], 'Yes': COLORS['danger']},
            opacity=0.65,
            title='Age vs Monthly Income (by Attrition)',
            labels={'MonthlyIncome': 'Monthly Income ($)', 'Age': 'Employee Age'},
            hover_data=['Department', 'JobRole']
        )
        chart_container(fig, 350)

    # ── Performance ───────────────────────────────────────────────────
    section_title("⭐ Performance Analysis")
    c1, c2 = st.columns(2)

    with c1:
        perf_dist = get_performance_distribution(df)
        rating_labels = {3: 'Excellent (3)', 4: 'Outstanding (4)',
                         1: 'Low (1)', 2: 'Good (2)'}
        labels = [rating_labels.get(i, str(i)) for i in perf_dist.index]
        fig = px.pie(
            names=labels,
            values=perf_dist.values,
            title='Performance Rating Distribution',
            color_discrete_sequence=COLORS['dept'],
            hole=0.4
        )
        chart_container(fig, 350)

    with c2:
        perf_attr = get_performance_attrition(df)
        fig = px.bar(
            perf_attr, x='PerformanceRating', y='AttritionRate',
            color='AttritionRate',
            color_continuous_scale='RdYlGn_r',
            title='Attrition Rate by Performance Rating (%)',
            text='AttritionRate',
            labels={'PerformanceRating': 'Performance Rating',
                    'AttritionRate': 'Attrition Rate (%)'}
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(coloraxis_showscale=False)
        chart_container(fig, 350)

    # ── Salary hike vs performance ────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(
            df, x='PerformanceRating', y='PercentSalaryHike',
            color='Attrition',
            color_discrete_map={'No': COLORS['success'], 'Yes': COLORS['danger']},
            title='Salary Hike % by Performance Rating & Attrition',
            labels={'PercentSalaryHike': 'Salary Hike (%)',
                    'PerformanceRating': 'Performance Rating'}
        )
        chart_container(fig, 350)

    with c2:
        # Job level vs income
        fig = px.box(
            df, x='JobLevel', y='MonthlyIncome',
            color='Attrition',
            color_discrete_map={'No': COLORS['success'], 'Yes': COLORS['danger']},
            title='Monthly Income by Job Level & Attrition',
            labels={'MonthlyIncome': 'Monthly Income ($)', 'JobLevel': 'Job Level'}
        )
        chart_container(fig, 350)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4: RETENTION STRATEGY
# ─────────────────────────────────────────────────────────────────────────────
def page_retention(df: pd.DataFrame):
    page_header(
        "Employee Retention Strategy",
        "Data-driven HR recommendations to reduce attrition and improve retention"
    )

    # ── High-risk segments ────────────────────────────────────────────
    section_title("🎯 High-Attrition Risk Segments")

    c1, c2 = st.columns(2)
    with c1:
        # Treemap of attrition by dept + role
        dept_role = df.groupby(['Department', 'JobRole']).agg(
            Left=('Attrition', lambda x: (x == 'Yes').sum()),
            Total=('Attrition', 'count')
        ).reset_index()
        dept_role['AttritionRate'] = (dept_role['Left'] / dept_role['Total'] * 100).round(1)
        dept_role['Label'] = dept_role['JobRole'] + f"<br>" + dept_role['AttritionRate'].astype(str) + "%"

        fig = px.treemap(
            dept_role,
            path=[px.Constant("All"), 'Department', 'JobRole'],
            values='Total',
            color='AttritionRate',
            color_continuous_scale='RdYlGn_r',
            title='Attrition Rate: Department → Job Role',
            hover_data={'AttritionRate': ':.1f'}
        )
        chart_container(fig, 420)

    with c2:
        # Overtime attrition
        ot = get_overtime_attrition(df)
        travel = get_travel_attrition(df)

        fig = make_subplots(rows=1, cols=2,
                            subplot_titles=('Overtime Impact', 'Travel Impact'))
        fig.add_trace(go.Bar(
            x=ot['OverTime'], y=ot['AttritionRate'],
            marker_color=[COLORS['success'] if v < 15 else COLORS['danger']
                          for v in ot['AttritionRate']],
            text=[f"{v:.1f}%" for v in ot['AttritionRate']],
            textposition='outside',
            name='Overtime'
        ), row=1, col=1)
        fig.add_trace(go.Bar(
            x=travel['BusinessTravel'], y=travel['AttritionRate'],
            marker_color=COLORS['dept'][:3],
            text=[f"{v:.1f}%" for v in travel['AttritionRate']],
            textposition='outside',
            name='Travel'
        ), row=1, col=2)
        fig.update_layout(title='Overtime & Travel Attrition Rates (%)',
                          showlegend=False)
        chart_container(fig, 420)

    # ── Experience factors ────────────────────────────────────────────
    section_title("📅 Experience & Tenure Analysis")
    c1, c2 = st.columns(2)

    with c1:
        tenure = get_tenure_attrition(df)
        fig = px.bar(
            tenure, x='TenureBand', y='AttritionRate',
            color='AttritionRate',
            color_continuous_scale='Reds',
            title='Attrition Rate by Tenure Band (%)',
            text='AttritionRate',
            labels={'TenureBand': 'Tenure Band', 'AttritionRate': 'Attrition Rate (%)'}
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(coloraxis_showscale=False)
        chart_container(fig, 350)

    with c2:
        promo = get_promotion_attrition(df)
        fig = px.bar(
            promo, x='PromoBand', y='AttritionRate',
            color='AttritionRate',
            color_continuous_scale='Oranges',
            title='Attrition by Years Since Last Promotion (%)',
            text='AttritionRate',
            labels={'PromoBand': 'Years Since Promotion',
                    'AttritionRate': 'Attrition Rate (%)'}
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(coloraxis_showscale=False)
        chart_container(fig, 350)

    # ── Correlation heatmap ───────────────────────────────────────────
    section_title("🔗 Attrition Correlation Analysis")
    num_df = df.select_dtypes(include=[np.number])
    corr_cols = [
        'AttritionFlag', 'Age', 'MonthlyIncome', 'YearsAtCompany',
        'YearsSinceLastPromotion', 'JobSatisfaction', 'EnvironmentSatisfaction',
        'WorkLifeBalance', 'OverTime_Enc', 'JobLevel', 'TotalWorkingYears',
        'DistanceFromHome', 'NumCompaniesWorked'
    ]
    available_corr = [c for c in corr_cols if c in num_df.columns]
    corr = num_df[available_corr].corr()

    fig = px.imshow(
        corr,
        color_continuous_scale='RdBu',
        zmin=-1, zmax=1,
        title='Correlation Matrix: Key HR Variables',
        text_auto='.2f',
        aspect='auto'
    )
    chart_container(fig, 500)

    # ── HR RECOMMENDATIONS ────────────────────────────────────────────
    section_title("💡 Data-Driven HR Recommendations")

    recs = generate_hr_recommendations(df)

    priority_order = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}
    recs_sorted = sorted(recs, key=lambda r: priority_order.get(r['priority'], 3))

    if recs_sorted:
        for rec in recs_sorted:
            priority = rec['priority']
            badge_html = f'<span class="badge badge-{priority}">{priority} PRIORITY</span>'
            st.markdown(f"""
            <div class="rec-card {priority}">
                <div class="rec-title">{rec['category']}{badge_html}</div>
                <div class="rec-finding">📌 <strong>Finding:</strong> {rec['finding']}</div>
                <div class="rec-action">✅ <strong>Recommendation:</strong> {rec['recommendation']}</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No strong attrition patterns identified. The workforce appears healthy!")

    # ── Disclaimer ────────────────────────────────────────────────────
    st.markdown("""
    <div style="background:#EBF5FB;border-radius:8px;padding:12px 16px;
                margin-top:16px;font-size:0.82rem;color:#1A5276;border-left:4px solid #2E86AB">
    <strong>⚠️ Analytical Note:</strong> These recommendations are based on observed
    associations in the dataset. Correlation does not imply causation. All HR
    interventions should be validated with additional qualitative research (exit interviews,
    stay interviews, employee surveys) before implementation.
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5: DATA EXPLORER
# ─────────────────────────────────────────────────────────────────────────────
def page_data_explorer(df: pd.DataFrame):
    page_header(
        "Employee Data Explorer",
        "Filter, explore and export employee records"
    )

    section_title("🔍 Filters")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        dept_options = ['All'] + sorted(df['Department'].dropna().unique().tolist())
        dept_filter = st.selectbox("Department", dept_options)

    with c2:
        role_options = ['All'] + sorted(df['JobRole'].dropna().unique().tolist())
        role_filter = st.selectbox("Job Role", role_options)

    with c3:
        gender_options = ['All'] + sorted(df['Gender'].dropna().unique().tolist())
        gender_filter = st.selectbox("Gender", gender_options)

    with c4:
        attrition_options = ['All', 'Yes (Left)', 'No (Active)']
        attrition_filter = st.selectbox("Attrition Status", attrition_options)

    # Additional numeric filters
    c5, c6 = st.columns(2)
    with c5:
        age_range = st.slider("Age Range",
                              int(df['Age'].min()), int(df['Age'].max()),
                              (int(df['Age'].min()), int(df['Age'].max())))
    with c6:
        income_range = st.slider(
            "Monthly Income Range ($)",
            int(df['MonthlyIncome'].min()), int(df['MonthlyIncome'].max()),
            (int(df['MonthlyIncome'].min()), int(df['MonthlyIncome'].max()))
        )

    # Apply filters
    filtered = df.copy()
    if dept_filter != 'All':
        filtered = filtered[filtered['Department'] == dept_filter]
    if role_filter != 'All':
        filtered = filtered[filtered['JobRole'] == role_filter]
    if gender_filter != 'All':
        filtered = filtered[filtered['Gender'] == gender_filter]
    if attrition_filter == 'Yes (Left)':
        filtered = filtered[filtered['Attrition'] == 'Yes']
    elif attrition_filter == 'No (Active)':
        filtered = filtered[filtered['Attrition'] == 'No']
    filtered = filtered[
        (filtered['Age'] >= age_range[0]) & (filtered['Age'] <= age_range[1]) &
        (filtered['MonthlyIncome'] >= income_range[0]) &
        (filtered['MonthlyIncome'] <= income_range[1])
    ]

    # Result summary
    section_title(f"📋 Employee Records ({len(filtered):,} of {len(df):,} employees)")

    display_cols = [
        'EmployeeNumber', 'Age', 'Gender', 'Department', 'JobRole', 'JobLevel',
        'MonthlyIncome', 'JobSatisfaction', 'EnvironmentSatisfaction',
        'WorkLifeBalance', 'YearsAtCompany', 'YearsSinceLastPromotion',
        'PerformanceRating', 'OverTime', 'BusinessTravel', 'Attrition'
    ]
    display_cols = [c for c in display_cols if c in filtered.columns]

    st.dataframe(
        filtered[display_cols].reset_index(drop=True),
        use_container_width=True,
        height=420
    )

    # Download
    @st.cache_data
    def convert_df(d):
        return d.to_csv(index=False).encode('utf-8')

    csv = convert_df(filtered[display_cols])
    st.download_button(
        label="⬇️ Download Filtered Data as CSV",
        data=csv,
        file_name='hr_filtered_employees.csv',
        mime='text/csv',
        type='primary'
    )

    # Quick stats on filtered set
    if len(filtered) > 0:
        section_title("📊 Quick Statistics (Filtered)")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("Records", f"{len(filtered):,}", "Matching employees")
        with c2:
            attr_pct = round((filtered['Attrition'] == 'Yes').mean() * 100, 1)
            kpi_card("Attrition Rate", f"{attr_pct}%", "In this selection",
                     "danger" if attr_pct > 20 else "success")
        with c3:
            kpi_card("Avg Income",
                     f"${filtered['MonthlyIncome'].mean():,.0f}",
                     "Monthly average")
        with c4:
            kpi_card("Avg Tenure",
                     f"{filtered['YearsAtCompany'].mean():.1f} yrs",
                     "Average years at company")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 6: PREDICTIVE ANALYTICS (Optional / Advanced)
# ─────────────────────────────────────────────────────────────────────────────
def page_predictive(df: pd.DataFrame):
    page_header(
        "Predictive Attrition Analytics",
        "Machine learning models to identify employees at higher risk of attrition"
    )

    st.markdown("""
    <div style="background:#EBF5FB;border-radius:8px;padding:14px 18px;
                margin-bottom:20px;border-left:5px solid #2E86AB;font-size:0.88rem;color:#1A5276">
    <strong>⚠️ IMPORTANT DISCLAIMER:</strong> The predictions below are <strong>risk indicators only</strong>.
    They are based on statistical patterns in historical data and should NOT be used to make
    decisions about individual employees. Use these insights for proactive HR planning, not
    individual performance evaluation or employment decisions.
    </div>""", unsafe_allow_html=True)

    # Train on button click to avoid blocking page load
    if st.button("🚀 Train Predictive Models", type="primary"):
        with st.spinner("Training models... This may take 30-60 seconds."):
            try:
                from src.prediction import train_and_evaluate, get_feature_importance, get_model_comparison_df
                results = train_and_evaluate(df)
                st.session_state['ml_results'] = results
                st.success("✅ Models trained successfully!")
            except Exception as e:
                st.error(f"Model training failed: {e}")
                return

    if 'ml_results' not in st.session_state:
        st.info("👆 Click the button above to train predictive models.")
        return

    results = st.session_state['ml_results']

    # ── Model comparison ──────────────────────────────────────────────
    section_title("📊 Model Performance Comparison")
    from src.prediction import get_model_comparison_df, get_feature_importance

    comp_df = get_model_comparison_df(results)
    st.dataframe(comp_df.style.highlight_max(axis=0, color='#D5F5E3')
                              .highlight_min(axis=0, color='#FADBD8'),
                 use_container_width=True)

    best = results.get('best_model_name', 'Random Forest')
    st.info(f"🏆 Best performing model: **{best}** (by F1-Score)")

    # ── Metrics per model ─────────────────────────────────────────────
    section_title("📈 Detailed Model Metrics")
    metric_names = ['accuracy', 'precision', 'recall', 'f1_score']
    model_names = [k for k in results.keys() if k != 'best_model_name']

    fig = go.Figure()
    for model in model_names:
        vals = [results[model][m] for m in metric_names]
        fig.add_trace(go.Bar(
            name=model,
            x=[m.replace('_', ' ').title() for m in metric_names],
            y=vals,
            text=[f"{v:.3f}" for v in vals],
            textposition='outside'
        ))
    fig.update_layout(
        title='Model Performance Metrics Comparison',
        barmode='group',
        yaxis=dict(range=[0, 1.15]),
        legend=dict(orientation='h', y=-0.2)
    )
    chart_container(fig, 420)

    # ── Confusion matrices ────────────────────────────────────────────
    section_title("🧮 Confusion Matrices")
    cols = st.columns(len(model_names))
    for idx, model in enumerate(model_names):
        with cols[idx]:
            cm = results[model]['confusion_matrix']
            fig = px.imshow(
                cm,
                labels=dict(x='Predicted', y='Actual', color='Count'),
                x=['No Attrition', 'Attrition'],
                y=['No Attrition', 'Attrition'],
                color_continuous_scale='Blues',
                title=f'{model}',
                text_auto=True,
                aspect='auto'
            )
            fig.update_layout(coloraxis_showscale=False)
            chart_container(fig, 320)

    # ── Feature importance ────────────────────────────────────────────
    if 'Random Forest' in results:
        section_title("🔑 Feature Importance (Random Forest)")
        fi = get_feature_importance(results, df)
        if not fi.empty:
            fig = px.bar(
                fi.head(15), x='Importance', y='Feature',
                orientation='h',
                color='Importance',
                color_continuous_scale='Blues',
                title='Top 15 Features Predicting Attrition Risk',
                labels={'Importance': 'Feature Importance Score', 'Feature': ''},
                text='Importance'
            )
            fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
            fig.update_layout(
                yaxis={'categoryorder': 'total ascending'},
                coloraxis_showscale=False
            )
            chart_container(fig, 500)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar(is_synthetic: bool):
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center;padding:16px 0 8px">
            <span style="font-size:2.5rem">📊</span>
            <div style="font-size:1.1rem;font-weight:700;margin-top:4px">HR Analytics</div>
            <div style="font-size:0.78rem;opacity:0.8">Employee Attrition Dashboard</div>
        </div>
        <hr style="border-color:rgba(255,255,255,0.3);margin:8px 0 16px">
        """, unsafe_allow_html=True)

        pages = {
            "🏠  HR Overview":          "overview",
            "😊  Employee Satisfaction": "satisfaction",
            "💰  Salary & Performance":  "salary",
            "🎯  Retention Strategy":    "retention",
            "🔍  Data Explorer":         "explorer",
            "🤖  Predictive Analytics":  "predictive"
        }
        selected = st.radio("Navigation", list(pages.keys()), label_visibility='collapsed')

        st.markdown("""
        <hr style="border-color:rgba(255,255,255,0.3);margin:16px 0 10px">
        <div style="font-size:0.75rem;opacity:0.7;text-align:center">
            HR Analytics Dashboard v1.0<br>
            IBM HR Dataset Analysis
        </div>""", unsafe_allow_html=True)

        return pages[selected], is_synthetic


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────────────────────
def main():
    inject_css()
    df = load_data()
    is_synthetic = df.attrs.get('is_synthetic', False)

    # Synthetic data warning (shown only if using generated data)
    if is_synthetic:
        st.markdown("""
        <div class="synthetic-banner">
        ⚠️ <strong>Synthetic Dataset Notice:</strong> Real IBM HR dataset not found.
        This dashboard is using a <strong>synthetically generated</strong> dataset for demonstration purposes.
        Findings shown are <strong>illustrative only</strong> and do not represent actual employee data.
        See <code>data/README.md</code> for instructions to download the real dataset.
        </div>""", unsafe_allow_html=True)

    page_key, _ = render_sidebar(is_synthetic)

    if page_key == "overview":
        page_overview(df)
    elif page_key == "satisfaction":
        page_satisfaction(df)
    elif page_key == "salary":
        page_salary_performance(df)
    elif page_key == "retention":
        page_retention(df)
    elif page_key == "explorer":
        page_data_explorer(df)
    elif page_key == "predictive":
        page_predictive(df)


if __name__ == "__main__":
    main()
