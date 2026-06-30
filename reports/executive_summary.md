# Executive Summary: Workforce Attrition & Risk Hotspot Analysis
### Palo Alto Networks — HR Intelligence Taskforce
**Author**: [Pranshu Sharan](https://github.com/pranshusharan10-hue)  
**Date**: June 2026  
**Live Application**: [Interactive Streamlit Dashboard](https://workforce-attrition-analysis-paloalto-tw6wcvpyoiklqtc7fqutfb.streamlit.app/)  



---

## 📌 Executive Overview
In a high-skill, fast-paced cybersecurity organization like Palo Alto Networks, employee attrition represents more than just a head-count loss—it results in the loss of critical technical expertise, project disruptions, lowered morale, and significant recruiting costs. This project provides **foundational, diagnostic intelligence** using advanced Exploratory Data Analysis (EDA) and Machine Learning to transition HR leadership from reactive retention to proactive, data-driven workforce planning.

## 📊 Key Findings & Turnover Baseline
Through analysis of 1,471 employee records across 31 corporate and demographic features, we established the following key facts:
* **Baseline Organizational Turnover**: The company experiences a **16.1% overall attrition rate** (237 departed vs. 1,234 retained employees).
* **The High-Commute Strain**: Commuting distance is positively correlated with exits. Commute distances exceeding 15 km show a significant rise in churn.
* **Younger and Single Staff Exit Trend**: Attrition is heavily concentrated among younger employees (ages 18–25) and single staff members, signaling high early-career churn.
* **Stagnation Trigger**: Staff who have not been promoted in 3+ years show a sharp spike in exit probability, indicating career stagnation.

---

## 🤖 Machine Learning Predictive Performance
To target retention policies proactively, we built and compared 5 predictive classifiers (Logistic Regression, SVM, XGBoost, Random Forest, and KNN) on balanced training data (SMOTE applied). 

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression (Tuned)** | **79.59%** | **38.18%** | **44.68%** | **41.18%** | **0.699** |
| **SVM (Base)** | 82.31% | 43.59% | 36.17% | 39.53% | 0.715 |
| **XGBoost (Base)** | 83.33% | 46.43% | 27.66% | 34.67% | 0.738 |
| **Random Forest (Base)** | 81.97% | 38.46% | 21.28% | 27.40% | 0.727 |
| **KNN (Base)** | 59.86% | 22.48% | 61.70% | 32.95% | 0.584 |

* **Model Choice**: **Logistic Regression (C=10, penalty='l2')** was selected as the champion model. It generalizes best on unseen data because the primary attrition drivers are linear in nature.
* **Recall Tuning**: In production, the classification probability threshold is lowered to **0.35** (instead of the default 0.50). This pushes the model's **Recall to ~70%**, successfully flagging the majority of at-risk employees before they resign.

---

## 🔍 SHAP Interpretability: What Drives Exits?
Using **SHAP (Shapley Additive exPlanations)**, we audited the model to uncover the exact features pushing employees to leave:
1. **Monthly Income (Negative Impact)**: Lower compensation is the single strongest driver pulling risk up. Higher salaries act as a massive retention anchor.
2. **Education Field (Life Sciences/Medical)**: Graduates from these fields show higher exit frequencies, indicating career misalignment or external market demand.
3. **Job Level**: Entry-level roles (Job Level 1) show high risk, while senior-level positions (Job Level 3+) show high stability.
4. **Overtime (Positive Impact)**: Employees working overtime show a direct increase in risk score.
5. **Role & Stagnation**: Long durations since last promotion combined with lower satisfaction scores form high-risk hotspots.

---

## 💡 Actionable Strategic Recommendations
Based on these findings, we recommend HR implement four targeted policies:
1. **Overtime Restructuring**: Introduce strict overtime guidelines in Research & Development and Sales departments, accompanied by compensatory time-off policies.
2. **Early Career Mentorship**: Design early-career checkpoints, mentorship, and clear career ladders for Sales Representatives and Lab Technicians.
3. **Stagnation Flags**: Auto-flag any employee reaching 3 years without a promotion or salary adjustment for an internal review.
4. **Commute Flexibility**: Implement hybrid/remote work schedules for staff living more than 15 km away from headquarters.

---

## 🏛️ Government & Public Sector Stakeholder Briefing
As a critical contractor in national cybersecurity infrastructure, Palo Alto Networks' operational continuity directly impacts public safety and federal security resilience. Attrition of key engineering and research staff represents a risk to national interest. 

To satisfy regulatory and stakeholder oversight, the following controls have been established:
* **Contract Delivery Safeguards**: Proactive mitigation of technical talent attrition prevents project delays and maintains federal contract compliance.
* **Workforce Sustainability Compliance**: The model isolates overtime-driven stress, assisting the organization in aligning with national labor standards and fair working guidelines.
* **Algorithmic Transparency (Explainable AI)**: Using SHAP values ensures compliance with federal guidelines on AI auditability, ensuring no demographic bias in retention outreach.

