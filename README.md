# Waze User Churn Prediction

## Project Overview
An end-to-end machine learning classification project built using the **PACE (Plan, Analyze, Construct, Execute)** framework to predict user churn on the Waze navigation app. By identifying key behavioral drivers of churn, this analysis helps product and leadership teams design targeted, non-intrusive user retention strategies.

---

## Dataset & Feature Engineering
* **Dataset:** 14,999 Waze user records (`14,299` retained after removing `700` rows with missing target labels).
* **Target Variable:** Binary user status (`retained` = `0` [82.3%], `churned` = `1` [17.7%]).
* **Engineered Features:**
  * `km_per_driving_day`: Average kilometers driven per active driving day.
  * `percent_sessions_in_last_month`: Ratio of recent monthly sessions to total sessions since onboarding.
  * `professional_driver`: Binary indicator for high-frequency drivers (`drives >= 60` and `driving_days >= 15`).
  * `total_sessions_per_day`: Average daily sessions since onboarding.
  * `km_per_hour`: Average driving speed in the last month.
  * `km_per_drive`: Mean distance per trip.
  * `percent_of_drives_to_favorite`: Proportion of total sessions routed to saved favorite locations.

---

## Modeling & Evaluation Results
The dataset was split using a stratified **60% Train / 20% Validation / 20% Test** workflow. Both **Random Forest** and **XGBoost** classifiers were tuned via 4-fold `GridSearchCV`, with **Recall** selected as the primary evaluation metric to minimize false negatives (missed churning users).

| Model | Dataset | Precision | Recall | F1 Score | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Random Forest (Tuned)** | Validation | 44.5% | 12.0% | 18.9% | 81.7% |
| **XGBoost (Champion)** | Validation | 42.3% | 16.2% | 23.4% | 81.2% |
| **XGBoost (Champion)** | **Test (Default 0.5 Threshold)** | **42.4%** | **18.1%** | **25.4%** | **81.1%** |

---

## Key Insights & Recommendations
1. **Top Churn Predictors:** Feature importance analysis showed that `km_per_hour`, `driven_km_drives`, `total_sessions`, `duration_minutes_drives`, and `n_days_after_onboarding` were the strongest signals driving predictions, with engineered behavioral features accounting for over half of the top predictors.
2. **Model Deployment Guidance:** At the default `0.5` probability threshold, the XGBoost model achieves an `18.1%` recall score—making it best suited for **exploratory product analysis** rather than automated, high-stakes retention interventions.
3. **Next Steps:** Incorporate granular trip-level telemetry (time of day, route types, road-hazard alert interactions, and unique origin/destination counts) and tune classification decision thresholds to capture a higher share of at-risk users.

---

## Tech Stack
* **Language:** Python 3
* **Libraries:** `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `xgboost`
* **Visualization:** Tableau Public
