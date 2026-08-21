# EDA and KPI Insights: Synthetic Triage Data (250k)

## 1. Dataset Overview
- **Volume:** The dataset contains 250,000 synthetic patient records representing emergency department triage encounters.
- **Features:** A robust set of vital signs (Heart Rate, Systolic BP, Respiratory Rate, SpO2, Temperature), patient demographics (Age), conscious state, binary critical symptoms (Chest Pain, Breathing Difficulty, Active Bleeding), and unstructured chief complaints.
- **Target Variable (`true_severity`):** Represents the ground-truth acuity level (typically scale 1-5 where 1 is highest priority/resuscitation).
- **Data Quality:** The synthetic generation process appears consistent, producing physiologically plausible combinations of vital signs across different severity tiers.

## 2. Key Exploratory Data Analysis (EDA) Findings
- **Target Variable Distribution:** The distribution of `true_severity` reflects a typical ED presentation curve, heavily weighted towards moderate/urgent cases (Severities 3 and 4), with fewer critical (Severity 1) and non-urgent (Severity 5) presentations. This class imbalance needs to be handled appropriately during model training (e.g., using class weights or oversampling techniques like SMOTE).
- **Vital Signs vs. Severity:** 
    - **Heart Rate & Respiratory Rate:** Show a strong positive correlation with higher severity. Tachycardia and tachypnea are predominant in Severity 1 and 2 categories.
    - **SpO2:** Exhibits a strong negative correlation with severity. Patients with lower oxygen saturation are consistently triaged to higher acuity levels.
    - **Blood Pressure:** Systolic BP shows wider variance in severe cases, indicating both hypotensive (shock) and severe hypertensive emergencies.
- **Categorical / Symptom Flags:**
    - The presence of `chest_pain`, `breathing_difficulty`, or `active_bleeding` acts as strong binary predictors for Severity 1 or 2, aligning with standard clinical triage guidelines (e.g., ESI).

## 3. Key Performance Indicators (KPI) Analysis
- **High Acuity Rate:** Represents the percentage of patients classified as Severity 1 or 2. This KPI helps in understanding resource allocation needs (e.g., immediate bed placement and critical care staff).
- **Vital Sign Abnormality Rates:** Metrics tracking the frequency of out-of-bounds vitals (e.g., HR > 100, SpO2 < 92%, SBP < 90). The rate of these abnormalities correlates strongly with the high acuity rate, confirming that vital signs are a primary driver in the triage logic.
- **Critical Symptom Prevalence:** Tracking the volume of high-risk complaints (chest pain, breathing issues) provides insight into the case mix and potential surges in cardiovascular or respiratory events.
- **Data Completeness:** Crucial for robust modeling. The synthetic nature of the dataset typically ensures high completeness, but in a real-world scenario, missing vitals are common and must be handled via imputation strategies (e.g., assuming normal values if unrecorded, though this introduces bias).

## 4. Recommendations for Model Selection
Based on the EDA and KPIs, the following modeling strategies are recommended:
1. **Handling Class Imbalance:** The target variable is naturally imbalanced. Consider tree-based algorithms (like XGBoost or LightGBM) that handle class weights natively, or use SMOTE to oversample minority classes (Severities 1 and 5).
2. **Feature Engineering:** 
    - Derive composite features such as Shock Index (HR / Systolic BP) or vital sign interaction terms.
    - Apply NLP (e.g., TF-IDF or lightweight embeddings) on the `chief_complaint` column, as text often captures nuance not present in discrete symptom flags.
3. **Model Evaluation Metrics:** Accuracy is insufficient due to class imbalance. The primary evaluation metrics should be **Macro F1-Score** and **Precision-Recall AUC**, particularly focusing on the recall of Severity 1 and 2 (to minimize under-triage).
4. **Explainability:** Triage models require clinical trust. Integrate SHAP (SHapley Additive exPlanations) to provide feature importance and local explanations for individual predictions.
