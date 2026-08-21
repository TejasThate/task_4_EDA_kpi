import json
import os

def create_notebook(cells, filename):
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    with open(filename, 'w') as f:
        json.dump(notebook, f, indent=2)

def md(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + '\n' for line in source.split('\n')]
    }

def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + '\n' for line in source.split('\n')]
    }

eda_cells = [
    md("# Advanced Exploratory Data Analysis (EDA)\n\nDataset: `synthetic_triage_data_250k.csv`\n\nThis notebook evaluates the dataset from a real-world clinical perspective, looking for data anomalies, segmenting by demographics, and using NLP on chief complaints."),
    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.feature_extraction.text import CountVectorizer\nimport warnings\nwarnings.filterwarnings('ignore')\n\n# Set plotting style\nsns.set_theme(style='whitegrid')"),
    md("## 1. Data Loading and Anomaly/Outlier Detection\nReal-world sensor data often contains artifacts. We check for physiologically impossible or extreme values."),
    code("df = pd.read_csv('../synthetic_triage_data_250k.csv')\nprint(f'Dataset Shape: {df.shape}')\n\n# Boxplots to spot extreme outliers\nvitals = ['heart_rate', 'systolic_bp', 'respiratory_rate', 'spo2', 'temperature_c']\nfig, axes = plt.subplots(1, 5, figsize=(20, 4))\nfor idx, vital in enumerate(vitals):\n    sns.boxplot(data=df, y=vital, ax=axes[idx], color='coral')\n    axes[idx].set_title(f'{vital} Anomalies')\nplt.tight_layout()\nplt.show()"),
    md("## 2. Missingness Analysis\nSimulating a check for Missing Data (MCAR/MAR)."),
    code("missing_data = df.isnull().sum()\nmissing_percent = (missing_data / len(df)) * 100\nprint('Missing Data Percentage:')\nprint(missing_percent[missing_percent > 0])\nif missing_percent.max() == 0:\n    print('Dataset has 100% completeness (Typical of synthetics, rare in real-world).')"),
    md("## 3. Demographic Stratification (Age Groups)\nTriage guidelines differ for pediatric, adult, and geriatric patients."),
    code("def categorize_age(age):\n    if age < 18: return 'Pediatric (<18)'\n    elif age <= 64: return 'Adult (18-64)'\n    else: return 'Geriatric (>=65)'\n\ndf['AgeGroup'] = df['age'].apply(categorize_age)\n\nplt.figure(figsize=(10, 5))\nsns.countplot(data=df, x='AgeGroup', hue='true_severity', palette='viridis')\nplt.title('Severity Distribution by Demographic Stratification')\nplt.show()"),
    md("## 4. NLP on Chief Complaints\nExtracting the most frequent bi-grams for high acuity (Severity 1 & 2) patients."),
    code("high_acuity_text = df[df['true_severity'].isin([1, 2])]['chief_complaint'].dropna()\nvectorizer = CountVectorizer(ngram_range=(2, 2), stop_words='english', max_features=10)\nX = vectorizer.fit_transform(high_acuity_text)\nfreqs = zip(vectorizer.get_feature_names_out(), X.sum(axis=0).tolist()[0])\nfreqs_sorted = sorted(freqs, key=lambda x: -x[1])\n\nterms, counts = zip(*freqs_sorted)\nplt.figure(figsize=(10, 5))\nsns.barplot(x=list(counts), y=list(terms), palette='magma')\nplt.title('Top 10 Bi-grams in High Acuity Chief Complaints')\nplt.show()")
]

create_notebook(eda_cells, '04_eda_kpi/EDA.ipynb')

kpi_cells = [
    md("# Advanced KPI Analysis\n\nEvaluating Key Performance Indicators for clinical governance and operational triage efficiency."),
    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\nsns.set_theme(style='whitegrid')\ndf = pd.read_csv('../synthetic_triage_data_250k.csv')"),
    md("## KPI 1: SIRS (Systemic Inflammatory Response Syndrome) Prevalence\nA critical real-world metric indicating potential sepsis. Criteria (2 or more): Temp > 38 or < 36, HR > 90, RR > 20."),
    code("sirs_temp = (df['temperature_c'] > 38) | (df['temperature_c'] < 36)\nsirs_hr = (df['heart_rate'] > 90)\nsirs_rr = (df['respiratory_rate'] > 20)\n\n# Count how many criteria are met per patient\ndf['SIRS_Score'] = sirs_temp.astype(int) + sirs_hr.astype(int) + sirs_rr.astype(int)\ndf['Meets_SIRS'] = df['SIRS_Score'] >= 2\n\nsirs_rate = df['Meets_SIRS'].mean() * 100\nprint(f'SIRS Criteria Met (>=2 conditions): {sirs_rate:.2f}% of population')\n\nplt.figure(figsize=(8,4))\nsns.countplot(data=df, x='true_severity', hue='Meets_SIRS', palette='Set1')\nplt.title('SIRS Positive Patients by Severity Level')\nplt.show()"),
    md("## KPI 2: Geriatric Acuity Ratio\nOlder adults often present atypically and require more resources. What percentage of the geriatric population is high acuity?"),
    code("geriatric = df[df['age'] >= 65]\ngeriatric_high_acuity = geriatric[geriatric['true_severity'].isin([1, 2])].shape[0]\ngeriatric_rate = (geriatric_high_acuity / geriatric.shape[0]) * 100\nprint(f'Geriatric High Acuity Rate (Severity 1 & 2): {geriatric_rate:.2f}%')"),
    md("## KPI 3: Under-Triage Risk Proxy\nPatients who have completely normal vital signs but are classified as Severity 1 or 2 (likely due to critical chief complaints). This represents the population where vital sign-based models fail."),
    code("normal_vitals = (\n    (df['heart_rate'].between(60, 100)) &\n    (df['systolic_bp'].between(90, 120)) &\n    (df['respiratory_rate'].between(12, 20)) &\n    (df['spo2'] >= 94) &\n    (df['temperature_c'].between(36.5, 37.5))\n)\n\nunder_triage_risk = df[normal_vitals & df['true_severity'].isin([1, 2])]\nrisk_rate = (under_triage_risk.shape[0] / df[df['true_severity'].isin([1, 2])].shape[0]) * 100\nprint(f'Percentage of High Acuity patients with completely NORMAL vitals: {risk_rate:.2f}%')\nprint(f'Total count: {under_triage_risk.shape[0]} patients')")
]

create_notebook(kpi_cells, '04_eda_kpi/KPI_analysis.ipynb')

print("Advanced notebooks generated successfully.")
