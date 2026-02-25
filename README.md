# 💳 Personal Loan Campaign Prediction
### AllLife Bank | Decision Tree | Classification | EDA

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python) 
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.2.2-orange?logo=scikit-learn) 
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![Domain](https://img.shields.io/badge/Domain-Banking%20%7C%20Finance-blue)

---

## 🏦 Business Context

AllLife Bank has a growing customer base, the majority of whom are **liability customers (depositors)**. The bank wants to convert these depositors into **personal loan customers** while retaining them as depositors — expanding the asset side of the business and earning more through loan interest.

A previous campaign had a **conversion rate of over 9%**, and the bank wants to use this data to build a smarter, more targeted approach for future campaigns.

---

## 🎯 Objective

> **Predict whether a liability customer will buy a personal loan**, identify the most significant customer attributes driving purchases, and determine which customer segments to target for maximum campaign ROI.

---

## 📊 Dataset

| Property | Value |
|---|---|
| Rows | 5,000 customers |
| Columns | 14 features |
| Target Variable | `Personal_Loan` (0 = No, 1 = Yes) |
| Missing Values | None |
| Class Imbalance | ~9% positive class (loan buyers) |

**Key Features:**
- `Age`, `Experience` — Demographic attributes
- `Income` — Annual income (in thousand dollars)
- `CCAvg` — Average monthly credit card spend
- `Education` — Undergrad / Graduate / Advanced
- `Family` — Family size
- `Mortgage` — House mortgage value
- `Securities_Account`, `CD_Account`, `Online`, `CreditCard` — Banking product usage

---

## 🔬 Approach & Methodology

```
Raw Data → EDA → Data Preprocessing → Feature Engineering → Model Building → Evaluation → Business Insights
```

### 1. Exploratory Data Analysis (EDA)
- Analyzed distribution of all 14 features using histograms, boxplots, and correlation heatmaps
- Identified key patterns: **higher income + higher CCAvg = more likely to take a loan**
- Detected and handled outliers in `Experience` (negative values)
- Engineered new feature: `Income_by_Education` (income segmented by education level)

### 2. Data Preprocessing
- Handled class imbalance using appropriate sampling strategies
- Encoded categorical variables
- Split data into 70% train / 30% test

### 3. Model Building
Built and compared multiple classification models:
- **Decision Tree Classifier** (primary model)
- Pre-pruning using `max_depth`, `min_samples_leaf`, `min_samples_split`
- Post-pruning using Cost Complexity Pruning (CCP alpha)
- Hyperparameter tuning using GridSearchCV with cross-validation

### 4. Feature Importance Analysis
Top predictors identified:
1. **Income by Education** — Highest predictor
2. **Income** — Strong positive correlation with loan uptake
3. **CCAvg** — Credit card spending as proxy for spending capacity
4. **Age** — Moderate predictor
5. **Experience** — Correlated with income and age

---

## 📈 Key Results

| Metric | Score |
|---|---|
| Model | Optimized Decision Tree |
| Key Finding | Income, CCAvg, and Education are top 3 predictors |
| Campaign Focus | High-income customers with graduate/professional education |

---

## 💡 Business Insights & Recommendations

1. **Target High-Income + High-CCAvg customers** — These profiles show the strongest propensity for personal loans
2. **Focus on graduate and professional degree holders** — Education level significantly predicts loan uptake
3. **Cross-sell strategy** — Customers with CD accounts are more likely to take personal loans; target CD account holders first
4. **Family size matters** — Larger families with higher income are prime candidates
5. **Online banking users** — Digital-first customers show higher engagement rates; prioritize for online campaigns

---

## 🛠 Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.8+ | Core programming language |
| Pandas 1.5.3 | Data manipulation and analysis |
| NumPy 1.25.2 | Numerical computation |
| Matplotlib 3.7.1 | Data visualization |
| Seaborn 0.13.1 | Statistical visualizations |
| Scikit-learn 1.2.2 | Model building and evaluation |
| GridSearchCV | Hyperparameter tuning |
| Google Colab | Development environment |

---

## 📁 Project Structure

```
personal-loan-prediction/
│
├── Sapna_AIML_ML_Project_notebook_.ipynb   # Main notebook with full analysis
├── README.md                                # Project documentation
└── data/                                    # Dataset (not included - proprietary)
```

---

## 🚀 How to Run

1. Clone this repository
2. Open `Sapna_AIML_ML_Project_notebook_.ipynb` in Google Colab or Jupyter Notebook
3. Upload the dataset to your Google Drive
4. Update the file path in the data loading cell
5. Run all cells sequentially

```bash
# Install required libraries
pip install numpy==1.25.2 pandas==1.5.3 matplotlib==3.7.1 seaborn==0.13.1 scikit-learn==1.2.2
```

---

## 👩‍💻 Author

**Sapna** | Senior AI Quality Engineer  
Post Graduate in AI/ML — University of Texas at Austin  
GitHub: [@sapna-ai-qe](https://github.com/sapna-ai-qe)

---
*Part of AI/ML Portfolio — UT Austin Post Graduate Program*
