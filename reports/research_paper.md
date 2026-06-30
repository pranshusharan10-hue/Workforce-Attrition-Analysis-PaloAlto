# Technical Research Paper: Workforce Attrition Patterns and Risk Hotspot Analysis at Palo Alto Networks

**Author**: [Pranshu Sharan](https://github.com/pranshusharan10-hue)  
**Date**: June 2026  
**Format**: Structured Technical Report  
**Live Application**: [Interactive Streamlit Dashboard](https://workforce-attrition-analysis-paloalto-tw6wcvpyoiklqtc7fqutfb.streamlit.app/)  



---

## Abstract
Employee attrition in high-technology, specialized sectors like cybersecurity introduces severe project disruptions, lowers team morale, and incurs significant recruitment costs. This paper presents an end-to-end data-driven methodology to predict and explain employee attrition at Palo Alto Networks. Using a dataset of 1,471 records across 31 features, we conducted an extensive Exploratory Data Analysis (EDA) and built a machine learning pipeline comparing five classification models. A tuned Logistic Regression model, optimized using SMOTE to handle class imbalance, emerged as the champion classifier, yielding an Accuracy of **79.59%** and an F1-Score of **41.18%**. To ensure transparency and trust, we integrated **SHAP (Shapley Additive exPlanations)** values, exposing `MonthlyIncome`, `JobLevel`, `OverTime`, and `YearsSinceLastPromotion` as the core determinants of turnover. Based on these insights, we propose four targeted retention frameworks for Palo Alto Networks' leadership.

---

## 1. Introduction & Business Context
In a high-skill, fast-paced cybersecurity organization like Palo Alto Networks, talent retention is a strategic necessity. The loss of engineers, architects, and sales directors does not simply mean a vacant seat; it leads to:
* **Loss of Proprietary Expertise**: Long-term security research and product development depend on institutional knowledge.
* **Recruitment Premiums**: Replacing specialized cyber talent often requires a 30%–50% salary premium compared to standard software roles.
* **Decreased Morale**: Higher attrition rates put pressure on remaining staff, leading to burnout.

HR leadership has historically operated on a reactive basis. The goal of this research is to build a diagnostic and predictive intelligence engine that allows HR to identify attrition risk *before* an employee resigns.

---

## 2. Dataset Description
The dataset contains 1,471 employee records and 31 features, spanning demographics, compensation, job details, workload, and satisfaction metrics.

### Key Fields:
* **Demographics**: `Age`, `Gender`, `MaritalStatus`, `Education`, `EducationField`, `DistanceFromHome`.
* **Job & Career**: `Department`, `JobRole`, `JobLevel`, `JobInvolvement`, `YearsAtCompany`, `YearsInCurrentRole`, `YearsSinceLastPromotion`, `YearsWithCurrManager`.
* **Workload & Compensation**: `BusinessTravel`, `OverTime`, `MonthlyIncome`, `PercentSalaryHike`, `StockOptionLevel`.
* **Subjective Ratings**: `EnvironmentSatisfaction`, `JobSatisfaction`, `RelationshipSatisfaction`, `WorkLifeBalance` (scored 1–4).

---

## 3. Data Cleaning & Validation (Phase 2)
Before modeling, raw data was validated:
* **Null Check**: Checked for missing values. The dataset was found to be clean, with zero missing entries.
* **Duplicate Check**: Checked for duplicates. No identical records were present.
* **Target Distribution**: Confirmed that `Attrition` is binary (0 or 1). The dataset exhibits an imbalance with **16.1%** representing departed employees (237 records) and **83.9%** representing retained employees (1,234 records).

---

## 4. Exploratory Data Analysis (Phase 3)
Key diagnostic findings from the EDA phase include:

### 4.1 Department & Role Hotspots
* **Research & Development (R&D)** is the largest department but has the lowest relative attrition rate (13.8%).
* **Sales** has a significantly higher attrition rate (20.6%), driven by job roles like **Sales Representatives** who exhibit a churn rate exceeding 39%.
* **Human Resources** has a smaller base but has an attrition rate of 19.0%.

### 4.2 Workload & Commute Strain
* **Overtime**: Employees who work overtime (`OverTime = Yes`) show an attrition rate of **30.9%**, compared to only **10.4%** for those who do not.
* **Commute Distance**: A clear positive correlation exists between `DistanceFromHome` and attrition. Employees commuting more than 15 km are twice as likely to exit.

### 4.3 Demographics & Tenure
* **Age**: Attrition is heavily skewed towards younger employees. The age group 18-25 has a 36.7% exit rate, which steadily drops as age increases.
* **Promotion Stagnation**: Employees who have not received a promotion in 3+ years show a sharp spike in exit probability.

---

## 5. Preprocessing & Feature Engineering (Phase 4)
To maximize model performance, we engineered several key domain features:
* `IncomePerLevel`: `MonthlyIncome` / `JobLevel`. Normalized compensation value.
* `YearsPerCompany`: `TotalWorkingYears` / (`NumCompaniesWorked` + 1). Loyalty indicator.
* `SatisfactionScore`: Average of environment, job, relationship satisfaction, and work-life balance.
* `HighRiskFlag`: Composite binary flag assigned to employees working overtime, travelling frequently, and showing low satisfaction.

We split the data using an 80/20 stratified split. Numeric columns were standardized using `StandardScaler`. To prevent the model from ignoring the minority class (leavers), we applied **SMOTE (Synthetic Minority Over-sampling Technique)** to the training set, balancing the classes to 986 instances each.

---

## 6. Model Training & Comparison (Phase 5)
Five classifiers were trained and cross-validated:
1. **Logistic Regression** (Champion): Accuracy = **79.59%**, F1 = **41.18%**, Recall = **44.68%**.
2. **Support Vector Machine (SVM)**: Accuracy = 82.31%, F1 = 39.53%, Recall = 36.17%.
3. **XGBoost**: Accuracy = 83.33%, F1 = 34.67%, Recall = 27.66%.
4. **Random Forest**: Accuracy = 81.97%, F1 = 27.40%, Recall = 21.28%.
5. **K-Nearest Neighbors (KNN)**: Accuracy = 59.86%, F1 = 32.95%, Recall = 61.70%.

### Justification for Selected Model:
Logistic Regression was selected over complex ensemble methods like XGBoost. Because the tabular features are mostly linear (e.g., lower income and higher commute distance correspond directly to higher risk), complex tree-based models overfit the synthetic SMOTE samples. Logistic Regression generalized best on the unseen test set, providing the highest F1-Score.

---

## 7. Model Interpretability with SHAP (Phase 6)
To make predictions actionable, we used SHAP values to explain the Logistic Regression model:
* **Monthly Income**: The strongest negative driver. Employees with lower salaries have highly positive SHAP values (greatly increasing attrition likelihood).
* **Job Level**: Entry-level employees have significantly higher attrition risk.
* **Overtime**: Working overtime acts as a major positive driver, pulling the output risk score upward.
* **Stagnation**: High values for `YearsSinceLastPromotion` combined with low `SatisfactionScore` are the primary indicators of risk.

---

## 8. Strategic HR Policy Recommendations
We recommend four specific interventions:
1. **Compensate Workload**: Introduce overtime thresholds and implement time-off-in-lieu programs in Sales and R&D.
2. **Re-evaluate Entry-Level Compensation**: Adjust the base salary of Job Level 1 roles (especially Sales Reps) to align closer to industry benchmarks.
3. **Proactive Career Development**: Implement career progression checks at the 2.5-year mark since the last promotion.
4. **Commute Relief**: Offer remote or hybrid schedules to employees whose commute exceeds 15 km.

---

## 9. Conclusion
This project establishes a transparent, machine learning-powered framework to analyze and predict attrition at Palo Alto Networks. By utilizing a tuned Logistic Regression model with SMOTE class balancing and SHAP explainability, HR leaders can accurately identify high-risk employees and take proactive, targeted actions to protect the company's technical core.
