# Waze User Churn Prediction — End-to-End Machine Learning Classification

## 1. Executive Summary & Business Problem
User retention is critical for navigation platforms like **Waze**, where daily active engagement directly drives real-time traffic accuracy and ad-supported revenue. The objective of this project is to identify the key behavioral factors driving user churn and build a predictive classification model capable of flagging at-risk users before they disengage.

Using the **PACE (Plan, Analyze, Construct, Execute)** data science framework, this project compares two ensemble tree-based algorithms—**Random Forest** and **XGBoost**—on historical user activity data to support data-driven retention strategies.

---

## 2. Dataset Overview
* **Source Data:** `waze_dataset.csv` containing `14,999` user records across `13` raw variables (`ID`, `label`, `sessions`, `drives`, `total_sessions`, `n_days_after_onboarding`, `total_navigations_fav1`, `total_navigations_fav2`, `driven_km_drives`, `duration_minutes_drives`, `activity_days`, `driving_days`, and `device`).
* **Data Cleaning:** Removed `700` rows (`~4.7%` of total records) with missing target labels (`label`), resulting in a clean modeling dataset of **`14,299` users**.
* **Class Distribution:**
  * **Retained (`0`):** `11,763` users (`82.3%`)
  * **Churned (`1`):** `2,536` users (`17.7%`)
* **Outlier Handling:** Exploratory analysis revealed heavy right-skew and extreme values in distance and speed metrics. Because tree-based ensemble models partition feature space using rank-order splits, outliers were preserved without distortion.

---

## 3. Feature Engineering & Preprocessing
To capture deeper behavioral patterns beyond raw counts, seven domain-specific features were engineered:

| Feature Name | Formula / Definition | Business Rationale |
| :--- | :--- | :--- |
| **`km_per_driving_day`** | `driven_km_drives / driving_days` (with `inf` replaced by `0`) | Measures average daily driving distance on active days. |
| **`percent_sessions_in_last_month`** | `sessions / total_sessions` | Captures recent engagement momentum relative to lifetime usage. |
| **`professional_driver`** | `1` if `drives >= 60` and `driving_days >= 15`, else `0` | Distinguishes high-frequency daily commuters/commercial drivers from casual users. |
| **`total_sessions_per_day`** | `total_sessions / n_days_after_onboarding` | Normalizes lifetime app usage by user tenure. |
| **`km_per_hour`** | `driven_km_drives / (duration_minutes_drives / 60)` | Identifies highway vs. city driving behavior and highlights telemetry anomalies. |
| **`km_per_drive`** | `driven_km_drives / drives` (with `inf` replaced by `0`) | Measures average trip length per drive. |
| **`percent_of_drives_to_favorite`** | `(total_navigations_fav1 + total_navigations_fav2) / total_sessions` | Approximates routine commuting vs. exploratory navigation to unfamiliar destinations. |

* **Encoding & Feature Selection:**
  * Encoded `device` into binary `device2` (`Android = 0`, `iPhone = 1`).
  * Encoded target `label` into binary `label2` (`retained = 0`, `churned = 1`).
  * Dropped non-informative identifier `ID` and raw string columns prior to modeling.

---

## 4. Modeling Workflow & Evaluation Strategy
* **Stratified Data Splitting (60 / 20 / 20):**
  * **Training Set:** `8,579` samples (`60%`) — used for 4-fold cross-validation and hyperparameter tuning.
  * **Validation Set:** `2,860` samples (`20%`) — used for unbiased champion model selection without test leakage.
  * **Test Set:** `2,860` samples (`20%`) — held out for final generalization assessment.
* **Primary Evaluation Metric — Recall:**
  * Because false positives (sending a helpful notification or survey to a loyal user) carry minimal business risk compared to false negatives (losing a churning user without intervention), models were optimized and selected using **Recall**.

---

## 5. Model Performance Comparison

| Model | Evaluation Split | Precision | Recall | F1 Score | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Random Forest (`GridSearchCV`)** | Cross-Validation (Train) | 45.7% | 12.7% | 19.8% | 81.9% |
| **XGBoost (`GridSearchCV`)** | Cross-Validation (Train) | 42.6% | 17.1% | 24.4% | 81.2% |
| **Random Forest (Tuned)** | Validation | 44.5% | 12.0% | 18.9% | 81.7% |
| **XGBoost (Champion)** | Validation | 42.3% | 16.2% | 23.4% | 81.2% |
| **XGBoost (Champion)** | **Test (Default 0.5 Threshold)** | **42.4%** | **18.1%** | **25.4%** | **81.1%** |

* **Optimal Champion Hyperparameters (`XGBClassifier`):** `learning_rate=0.1`, `max_depth=6`, `min_child_weight=5`, `n_estimators=300`, `objective='binary:logistic'`.

---

## 6. Key Findings & Strategic Recommendations
1. **Engineered Features Drive Predictive Power:**
   * Feature importance rankings revealed that `km_per_hour`, `driven_km_drives`, `total_sessions`, `duration_minutes_drives`, and `n_days_after_onboarding` were the top predictors—with engineered behavioral features accounting for **more than half of the top 10 features**.
2. **Deployment & Threshold Guidance:**
   * At the default `0.5` probability threshold, the XGBoost model achieves an **`18.1%` recall score**, outperforming both Random Forest (`12.0%`) and the baseline Logistic Regression model (`~9.0%`). However, because it misses a large proportion of churning users, it should be used for **exploratory behavioral insights** rather than automated, high-stakes interventions.
3. **Future Improvements:**
   * **Threshold Tuning:** Lowering the decision threshold on predicted probabilities can substantially increase recall when low-cost retention nudges are used.
   * **Richer Telemetry Data:** Collecting trip-level timestamps, geographic regions, road-hazard alert reporting/confirmation counts, and monthly unique origin/destination pairs would significantly strengthen predictive signal.

---

## 7. Repository Structure & Tech Stack
* `Activity_Course 6 Waze project lab.ipynb` — Complete Jupyter Notebook containing data preprocessing, feature engineering, GridSearchCV tuning, validation/test evaluation, confusion matrix, and feature importance plots.
* **Tech Stack:** Python 3, `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `xgboost`, Tableau Public.
