# 🏦 Geldium AI-Powered Collections Strategy

<div align="center">

![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![Domain](https://img.shields.io/badge/Domain-FinTech%20%7C%20Credit%20Risk-blue)
![AI](https://img.shields.io/badge/AI-XGBoost%20%2B%20SHAP-orange)
![Ethics](https://img.shields.io/badge/Ethics-ECOA%20Compliant-purple)
![Simulation](https://img.shields.io/badge/Simulation-Tata%20iQ-red)

**An end-to-end AI transformation consulting project for Geldium Financial Services**  
*Predicting credit card delinquency and designing an agentic AI-powered collections system*

[📊 View EDA Report](#-task-1--exploratory-data-analysis) · [🤖 Model Plan](#-task-2--predictive-model-plan) · [📋 Business Summary](#-task-3--business-summary-report) · [🖥️ Presentation](#-task-4--ai-collections-system-presentation)

</div>

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Business Problem](#-business-problem)
3. [Dataset Summary](#-dataset-summary)
4. [Task 1 — EDA](#-task-1--exploratory-data-analysis)
5. [Task 2 — Model Plan](#-task-2--predictive-model-plan)
6. [Task 3 — Business Summary](#-task-3--business-summary-report)
7. [Task 4 — Presentation](#-task-4--ai-collections-system-presentation)
8. [Key Findings](#-key-findings-at-a-glance)
9. [Model Architecture](#-model-architecture)
10. [Ethical Guardrails](#-ethical-guardrails--responsible-ai)
11. [Repository Structure](#-repository-structure)
12. [Tools & Technologies](#-tools--technologies)
13. [About the Simulation](#-about-the-simulation)

---

## 🎯 Project Overview

This project is a full-cycle **AI transformation consulting engagement** completed as part of the **Tata iQ virtual simulation**. The client, **Geldium Financial Services**, is a digital lending company that has observed a significant increase in credit card delinquency rates — with more customers missing payments beyond the 30-day threshold.

As the AI Transformation Consultant, the goal was to:

- Analyse customer data to identify delinquency risk patterns
- Build a predictive model logic using GenAI to forecast delinquency likelihood
- Develop structured intervention strategies for the Collections team
- Design an agentic AI-powered collections system with ethical guardrails

> **"We've made strong progress in identifying who is at risk. Now we need to design a system that can act on that information in real time."**  
> — Charithra, Head of Collections, Geldium

---

## 💼 Business Problem

Geldium's Collections team relied entirely on **manual, rules-based outreach** and **historical trend analysis**, which created three critical problems:

| Problem | Impact |
|---|---|
| No early warning system | Customers only flagged after 30+ days past due — too late for low-cost intervention |
| Manual case handling | Agents spent equal time on low-risk and high-risk accounts — inefficient |
| No personalisation | All customers received the same outreach regardless of risk level or circumstances |
| Lack of fairness oversight | No systematic check for bias in who gets contacted and how |

**The Solution:** An AI-powered, agentic collections system that scores customers monthly, assigns them to risk tiers, automates low-touch outreach, and escalates only the highest-risk cases to human agents — with full explainability and ethical guardrails built in.

---

## 📂 Dataset Summary

| Attribute | Detail |
|---|---|
| **Total Records** | 500 customer profiles |
| **Total Features** | 19 columns |
| **Target Variable** | `Delinquent_Account` (binary: 1 = 30+ days past due) |
| **Class Distribution** | 80 delinquent (16%) \| 420 non-delinquent (84%) |
| **Static Features** | Age, Income, Credit Score, Credit Utilization, Missed Payments, Loan Balance, DTI Ratio, Employment Status, Account Tenure, Credit Card Type, Location |
| **Behavioural Features** | Month_1 to Month_6 — payment status per month (On-time / Late / Missed) |

### Missing Values Identified

| Feature | Missing Count | % Missing | Treatment |
|---|---|---|---|
| Income | 39 | 7.8% | Synthetic Normal Distribution |
| Loan Balance | 29 | 5.8% | Median Imputation |
| Credit Score | 2 | 0.4% | Median Imputation |

---

## 📊 Task 1 — Exploratory Data Analysis

**Objective:** Review the dataset, address data quality issues, detect risk patterns, and produce an EDA report.

### Steps Completed

**Step 1 — Dataset Review**
- Mapped all 19 features, confirmed data types, and identified the binary target variable
- Confirmed 500 unique Customer IDs — no duplicate records
- Identified 3 features with missing values and 2 structural data quality issues

**Step 2 — Missing Data & Imputation**

| Feature | Method | Rationale |
|---|---|---|
| **Income (7.8%)** | Synthetic Normal Distribution — μ=$108,380, σ=$53,662, bounded [$15K–$200K] | Moderate missingness on a key predictive feature; preserves distributional properties. Employment group means were nearly identical ($104K–$111K), validating global parameterisation. |
| **Loan Balance (5.8%)** | Median Imputation — median = $45,776 | Right-skewed distribution; median is more robust than mean to high-balance outliers |
| **Credit Score (0.4%)** | Median Imputation — median = 586 | Minimal missingness; simple central tendency imputation is industry standard below 1% |

> **Best-practice methods for Credit Utilization (if missing in future):** KNN Imputation using correlated features (Credit Score, Income, DTI) or MICE (Multiple Imputation by Chained Equations) for production systems.

**Step 3 — Data Quality Fixes**

| Issue | Records Affected | Resolution |
|---|---|---|
| Employment Status inconsistency | 158 records | Standardised 'EMP', 'employed', 'Employed' → 'Employed'; 'retired' → 'Retired' |
| Credit Utilization > 100% | 4 records | Capped at 1.0; binary flag column added |

**Step 4 — Key Risk Patterns Detected**

```
Delinquency by Credit Card Type:
  Business   → 21.3%  ← HIGHEST
  Student    → 17.9%
  Gold       → 14.4%
  Standard   → 12.8%
  Platinum   → 11.8%  ← LOWEST

Delinquency by Employment Status:
  Unemployed    → 19.4%  ← HIGHEST
  Employed      → 17.1%
  Self-Employed → 16.3%
  Retired       → 11.5%  ← LOWEST

Delinquency by Age Group:
  46–55 → 22.3%  ← HIGHEST (counter-intuitive finding)
  26–35 →  7.4%  ← LOWEST

Credit Score Distribution:
  Subprime (<500)      → 36.7% of portfolio  ← Significant concentration risk
  Near Prime (500–649) → 24.7%
  Prime (650–749)      → 24.1%
  Super Prime (750+)   → 14.5%
```

> ⚠️ **Key Insight:** All numeric feature correlations with delinquency are below 0.05 — too weak for linear models. The signal lives in **feature interactions**, not individual features. A non-linear model (XGBoost) is required.

---

## 🤖 Task 2 — Predictive Model Plan

**Objective:** Design model logic using GenAI, justify the model choice, and define a comprehensive evaluation strategy.

### Model Selected: XGBoost + SHAP

XGBoost (Extreme Gradient Boosting) was selected as the primary model. Here's why:

| Criterion | Why XGBoost Wins |
|---|---|
| **Accuracy** | Captures non-linear feature interactions that logistic regression misses. AUC-ROC of 0.80–0.90+ on comparable credit risk datasets |
| **Transparency** | Integrated with SHAP to produce top-3 human-readable risk reasons per customer |
| **Ease of Implementation** | Open-source Python library; trains in under 30 seconds on 500 records |
| **Financial Relevance** | Industry-standard in credit risk at major financial institutions globally |
| **Geldium Fit** | Handles mixed feature types natively; maps to 4-tier collections workflow |

### Model Comparison

| Model | Accuracy | Explainability | Imbalance Handling | Verdict |
|---|---|---|---|---|
| **XGBoost + SHAP** | High | High | Strong | ✅ Primary Model |
| LightGBM | High | High | Strong | Alternative |
| Random Forest | Medium-High | Medium | Moderate | Feature selection only |
| Logistic Regression | Medium | High | Weak | Baseline benchmark |
| Neural Network | High | Low | Moderate | ❌ Overkill for 500 records |
| Decision Tree (single) | Low | High | Very Weak | ❌ Overfits |

### Model Pipeline (Pseudo-Code)

```python
# STEP 1 — Data Ingestion & Cleaning
df = load_data('geldium_cleaned_dataset.csv')
df = encode(df, columns=['Employment_Status', 'Credit_Card_Type'])
payment_map = {'On-time': 1, 'Late': 0, 'Missed': -1}
for month in ['Month_1', ..., 'Month_6']:
    df[month] = df[month].map(payment_map)

# STEP 2 — Feature Engineering
df['payment_trend']       = df['Month_6'] - df['Month_1']
df['missed_6m']           = (df[months] == -1).sum(axis=1)
df['consecutive_misses']  = compute_max_streak(df, value=-1)
df['util_income_ratio']   = df['Credit_Utilization'] / (df['Income'] / 100000)
df.drop(columns=['Age', 'Location'], inplace=True)  # ECOA compliance

# STEP 3 — Train/Test Split + SMOTE
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)
X_train_bal, y_train_bal = SMOTE(random_state=42).fit_resample(X_train, y_train)

# STEP 4 — XGBoost Training
model = xgb.XGBClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.05,
    scale_pos_weight=5.25,  # 420/80 class ratio
    eval_metric='auc'
)
cv_model = GridSearchCV(model, param_grid, cv=5, scoring='roc_auc')
cv_model.fit(X_train_bal, y_train_bal)

# STEP 5 — SHAP Explainability
explainer   = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test)
# → Top-3 reasons per customer generated automatically

# STEP 6 — Risk Tier Assignment
def assign_tier(prob):
    if   prob >= 0.75: return 'Tier 1 — Critical'
    elif prob >= 0.50: return 'Tier 2 — High Risk'
    elif prob >= 0.30: return 'Tier 3 — Moderate'
    else:              return 'Tier 4 — Watch'
```

### Evaluation Metrics

| Metric | Target | Why It Matters |
|---|---|---|
| AUC-ROC | > 0.80 | Overall discrimination between delinquent and non-delinquent |
| Precision-Recall AUC | > 0.65 | More informative than AUC-ROC for imbalanced classes |
| F1-Score (delinquent) | > 0.60 | Balances precision and recall for minority class |
| Recall (delinquent) | > 0.75 | Catching real delinquents is more important than false alarms |
| KS Statistic | > 0.35 | Industry-standard credit risk separation metric |
| False Positive Rate | < 20% | Protects customer relationships from unnecessary contact |

> ⚠️ **Plain accuracy is NOT used.** A naive "predict no delinquency" model scores 84% accuracy while catching zero at-risk customers — useless for collections.

---

## 📋 Task 3 — Business Summary Report

**Objective:** Prepare a two-page report for the Head of Collections with key insights, a SMART recommendation, and ethical considerations.

### Key Risk Findings

| # | Insight | Segment | Impact |
|---|---|---|---|
| 1 | Worsening 6-month payment trend | All segments | Strongest early-warning signal — 3× worse in delinquent accounts |
| 2 | Business card 21.3% delinquency | 108 Business card holders | Highest-risk product segment — nearly 2× Platinum |
| 3 | Subprime score concentration | 183 customers (36.7%) | Portfolio-level fragility — vulnerable to macroeconomic shocks |
| 4 | 46–55 age band peak risk | 94 customers | 22.3% rate — highest of any age group (counter-intuitive) |
| 5 | Unemployed customers | 93 customers | 19.4% rate — highest employment group risk |

### SMART Recommendation

> **Launch a Business Card Early-Intervention Programme** — triggered automatically when the AI model assigns a Business card customer a delinquency probability above 50%, delivering a dedicated agent call within 5 business days with a personalised payment restructuring offer, before the 30-day threshold is crossed.

| SMART | Detail |
|---|---|
| **Specific** | Dedicated outbound workflow for Business card Tier 1/2 customers — restructuring plan or 60-day deferral |
| **Measurable** | Reduce Business card delinquency from 21.3% to below 14% within 6 months |
| **Actionable** | Uses existing agent team + CRM API integration — no new headcount required |
| **Relevant** | Highest-rate, highest-balance segment — maximises impact per agent hour |
| **Time-bound** | Pilot launch in 30 days; full review at 90 days; rollout decision at 6 months |

### Estimated ROI

```
23 currently delinquent Business card customers
× Average loan balance ~$48,654
× 50% recovery rate from early intervention
= $559,521 potential one-cycle recovery

Agent cost: 23 customers × 15 min × blended rate ≈ $3,450

Estimated ROI: 160:1
```

---

## 🖥️ Task 4 — AI Collections System Presentation

**Objective:** Design an agentic AI framework for continuous, self-improving collections outreach with responsible AI guardrails.

### System Architecture — 4-Stage Pipeline

```
┌─────────────┐    ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  1. INPUTS  │───▶│ 2. DECISION LOGIC│───▶│   3. ACTIONS     │───▶│   4. LEARNING    │
│             │    │                  │    │                  │    │                  │
│ Credit score│    │ XGBoost scores   │    │ Tier 1: Agent    │    │ Track outcomes   │
│ 6M payments │    │ SHAP explains    │    │ Tier 2: Call+SMS │    │ Retrain model    │
│ Employment  │    │ Tier 1–4 assign  │    │ Tier 3: Email    │    │ PSI monitoring   │
│ Income/DTI  │    │                  │    │ Tier 4: App push │    │ Quarterly update │
└─────────────┘    └──────────────────┘    └──────────────────┘    └──────────────────┘
        └──────────────────────────────────────────────────────────────────┘
                                    CLOSED LEARNING LOOP
```

### Autonomous vs Human Oversight

| 🤖 Autonomous (AI Handles) | 👤 Human Oversight Required |
|---|---|
| Monthly risk scoring of all customers | Tier 1 hardship programme offers |
| Tier 3 & 4 email/SMS outreach | Risk tier override with documented reason |
| SHAP reason code generation | Model deployment approval (Ethics Committee) |
| CRM call queue population | Adverse action notice sign-off (Compliance) |
| PSI drift monitoring & alerts | Customer complaint investigation |
| Data ingestion & feature engineering | Quarterly bias audit review |

### 6 Responsible AI Guardrails

```
1. FAIRNESS & BIAS PREVENTION
   → Age and Location permanently excluded (ECOA / Fair Lending)
   → Monthly disparate impact tests — 80% rule enforced
   → SHAP proxy audit for correlated protected attributes

2. EXPLAINABILITY — NO BLACK BOXES
   → Top-3 SHAP reasons surfaced to agents at call time
   → Plain-English explanations available to customers on request
   → Adverse action notices cite specific model reasons (CFPB/FCRA)

3. REGULATORY COMPLIANCE
   → Aligned with ECOA, FCRA, CFPB Treating Customers Fairly (TCF)
   → Full audit trail: timestamps, feature values, tier assignments
   → Compliance Officer review before any adverse action issued

4. HUMAN-IN-THE-LOOP CONTROLS
   → Tier 1 decisions require human sign-off
   → Ethics & Risk Committee approves every model version
   → Champion-challenger: new model tested on 10% before full rollout

5. ADAPTIVE GOVERNANCE & DRIFT CONTROL
   → PSI monitored monthly — PSI > 0.25 triggers model review
   → Quarterly retraining on rolling 12-month outcome data
   → Version-controlled model registry with sign-off process

6. DATA PRIVACY & CUSTOMER RIGHTS
   → Only lawfully collected data used for scoring
   → No unnecessary PII in model training data
   → Customers can request manual review of any AI decision
```

### Expected Business Impact

| Business KPI | Target |
|---|---|
| Delinquency Rate | 16% → below 10% within 12 months |
| Charge-Off Recovery | 50%+ of Tier 1 accounts recovered |
| Collections Cost per Account | 40% reduction through automation |
| Agent Productivity | 50% more accounts handled per agent per week |
| Business Card ROI | 160:1 pilot; 80:1 at full scale |
| Model Performance | AUC-ROC > 0.80, Recall > 75% maintained quarterly |

### 4-Phase Deployment Roadmap

```
PHASE 1 — Weeks 1–4 (Model Deploy)
  ├─ Integrate XGBoost model into CRM batch pipeline
  ├─ Surface SHAP reasons to agent dashboard
  └─ Launch Business Card pilot (23 high-risk accounts)

PHASE 2 — Weeks 5–8 (Automate Outreach)
  ├─ Go-live with Tier 3 & 4 automated SMS/email
  ├─ Configure escalation rules for Tier 1 & 2 queue
  └─ Train collections agents on AI dashboard

PHASE 3 — Month 3 (Review & Tune)
  ├─ 90-day pilot review: delinquency rate vs baseline
  ├─ Bias audit & disparate impact report
  └─ Threshold tuning based on precision-recall outcomes

PHASE 4 — Month 6–12 (Full Rollout)
  ├─ Full portfolio deployment across all 500+ customers
  ├─ Quarterly model retraining pipeline live
  └─ Ethics & Governance committee review for scale-up
```

---

## 📈 Key Findings at a Glance

```
┌─────────────────────────────────────────────────────────────┐
│                  PORTFOLIO RISK SNAPSHOT                    │
├─────────────────┬───────────────────────────────────────────┤
│ Total Customers │ 500                                       │
│ Delinquency Rate│ 16.0% (80 accounts)                       │
│ Highest Risk    │ Business cards — 21.3%                    │
│ Highest Age Risk│ 46–55 years — 22.3%                       │
│ Subprime Band   │ 36.7% of portfolio (score < 500)          │
│ Best Predictor  │ 6-month payment trend (not credit score)  │
│ Excluded Vars   │ Age, Location (regulatory compliance)     │
└─────────────────┴───────────────────────────────────────────┘
```

---

## 🏗️ Model Architecture

```
RAW DATA (500 customers, 19 features)
        │
        ▼
DATA CLEANING & IMPUTATION
  ├─ Income: Synthetic N(108380, 53662) — 39 records
  ├─ Loan Balance: Median $45,776 — 29 records
  ├─ Credit Score: Median 586 — 2 records
  └─ Employment_Status: Standardised labels
        │
        ▼
FEATURE ENGINEERING
  ├─ payment_trend = Month_6_score - Month_1_score
  ├─ missed_6m = count of -1 values across 6 months
  ├─ consecutive_misses = max streak of missed payments
  └─ util_income_ratio = Credit_Utilization / (Income/100000)
        │
        ▼
TRAIN/TEST SPLIT (80/20, stratified)
        │
        ▼
SMOTE OVERSAMPLING (balance minority delinquent class)
        │
        ▼
XGBoost TRAINING (GridSearchCV, 5-fold CV)
  └─ scale_pos_weight = 5.25 (420/80 class ratio)
        │
        ▼
SHAP EXPLAINABILITY LAYER
  └─ Top-3 feature contributions per customer
        │
        ▼
RISK TIER ASSIGNMENT
  ├─ Tier 1 (≥75%): Critical
  ├─ Tier 2 (50–74%): High Risk
  ├─ Tier 3 (30–49%): Moderate
  └─ Tier 4 (<30%): Watch
        │
        ▼
COLLECTIONS INTERVENTION
  └─ Agent call / SMS / Email / App notification
        │
        ▼
OUTCOME TRACKING → MODEL RETRAINING LOOP
```

---

## 🛡️ Ethical Guardrails & Responsible AI

This project was designed with **fairness and transparency as core requirements**, not afterthoughts.

### Features Permanently Excluded

| Feature | Reason for Exclusion |
|---|---|
| **Age** | Direct use in credit decisions violates the Equal Credit Opportunity Act (ECOA) in the US |
| **Location** | Geographic proxies can encode racial or socioeconomic bias — Fair Lending risk |

### Ongoing Bias Monitoring
- **Monthly disparate impact tests** across Employment_Status and Credit_Card_Type
- **80% rule enforced** — if any group's predicted delinquency rate deviates >20% from average, model is reviewed
- **SHAP proxy audit** — checks whether excluded features are re-entering through correlated inputs (e.g., Account_Tenure correlating with Age)

### Regulatory Alignment
- **ECOA** — Equal Credit Opportunity Act: no protected characteristics in model inputs
- **FCRA** — Fair Credit Reporting Act: specific reasons required for adverse actions
- **CFPB TCF** — Treating Customers Fairly: hardship-first design for critical accounts
- **GDPR Principles** — Minimum necessary data; audit trail; right to human review

---

## 📁 Repository Structure

```
geldium-ai-collections/
│
├── README.md                                    ← You are here
│
├── data/
│   ├── Delinquency_prediction_dataset.xlsx      ← Original raw dataset (500 customers)
│   └── Geldium_Cleaned_Dataset.xlsx             ← Post-imputation cleaned dataset
│
├── reports/
│   ├── Geldium_EDA_Report.xlsx                  ← Full EDA workbook (5 sheets)
│   ├── Geldium_EDA_Final_Report.docx            ← EDA summary report (Word)
│   ├── Geldium_ModelPlan.docx                   ← Predictive model plan (Word)
│   └── Geldium_BusinessSummary.docx             ← Business summary for Head of Collections
│
└── presentation/
    └── Geldium_AI_Collections_Strategy.pptx     ← 7-slide strategy deck
```

---

## 🛠️ Tools & Technologies

| Category | Tool / Technology |
|---|---|
| **Data Analysis** | Python, Pandas, NumPy |
| **Machine Learning** | XGBoost, Scikit-learn, SMOTE (imbalanced-learn) |
| **Explainability** | SHAP (SHapley Additive exPlanations) |
| **Statistical Imputation** | Normal Distribution (NumPy), Median Imputation |
| **Reporting** | Microsoft Excel, Microsoft Word (.docx) |
| **Presentation** | Microsoft PowerPoint (.pptx) |
| **GenAI Tool** | Claude (Anthropic) — model logic generation, EDA summarisation |
| **Compliance Standards** | ECOA, FCRA, CFPB TCF, Fair Lending |

---

## 🎓 About the Simulation

This project was completed as part of the **Tata iQ AI Transformation Virtual Simulation** on Forage.

**What the simulation covered:**
- Real-world financial services AI consulting scenario
- End-to-end data analysis, model planning, and strategy delivery
- Responsible AI practices in regulated industries
- Business communication for non-technical stakeholders

**Skills demonstrated:**
- Exploratory Data Analysis (EDA) with actionable insights
- Predictive model design and justification
- Ethical AI principles for financial decision-making
- Stakeholder-ready business reporting and presentation

---

## 📬 Contact

If you found this project useful or want to discuss AI in financial services, feel free to connect!

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/sanjaychoudhari09/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/Sanjaymo)

---

<div align="center">

**⭐ If this project helped you, please give it a star!**

*Built as part of Tata iQ AI Transformation Simulation | March 2026*

</div>
