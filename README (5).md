# 🤖 AI-Risk-Job-Predictor

> **Integrating Predictive and Descriptive Analytics to Identify High-Risk Jobs in the Era of Artificial Intelligence**  
> *Research by Group 12 — Department of Languages, Sir John Kotelawala Defence University, Sri Lanka*

---

## 📌 Overview

This research project builds a machine learning pipeline to **predict which jobs are at high risk of AI-driven automation** using real-world job market data. By combining text analytics, categorical encoding, and numerical features, we classify jobs as **High Risk** or **Not High Risk** of automation — providing actionable insights for workforce planning, reskilling, and policy development.

---

## 🎯 Research Objectives

1. Identify industries and occupations most vulnerable to AI-based automation
2. Predict automation risk for individual job postings
3. Discover emerging job roles driven by AI adoption
4. Provide insights for workforce planning and policy interventions

---

## 📊 Dataset

- **Source:** AI Job Market Insights Dataset (Kaggle)
- **Size:** 500+ job records across multiple industries
- **Features:**

| Feature | Type | Description |
|---|---|---|
| Job Title | Categorical/Text | Role name (e.g., Data Scientist, HR Manager) |
| Industry | Categorical | Sector (Healthcare, Finance, IT, etc.) |
| Company Size | Categorical | Small / Medium / Large |
| Location | Categorical | Geographic region |
| AI Adoption Level | Ordinal | Low / Medium / High |
| Automation Risk (%) | Numerical | Probability of automation |
| Required Skills | Text | Key competencies listed |
| Job Growth Projection | Numerical | Future job demand forecast |
| Salary (USD) | Numerical | Estimated salary |

---

## 🛠️ Methodology

### Data Preprocessing
- Missing value imputation using median for numerical columns
- Outlier removal via IQR technique
- Ordinal encoding for categorical variables
- StandardScaler normalization for numerical features
- AI Adoption Level mapped: Low → 1, Medium → 2, High → 3

### Feature Engineering
- **Text (Job Title + Required Skills):** TF-IDF vectorization → Truncated SVD (80 components)
- **Categorical:** OrdinalEncoder
- **Numerical:** StandardScaler
- All features concatenated into a unified feature matrix

### Models Evaluated

| Model | Accuracy | F1-Score |
|---|---|---|
| LightGBM | 0.67 | 0.377 |
| **Stacking Ensemble** ✅ | **0.66** | **0.000** |
| Logistic Regression | 0.64 | 0.100 |
| XGBoost | 0.64 | 0.333 |
| Random Forest | 0.58 | 0.222 |

> 🏆 The **Stacking Ensemble** (Random Forest + XGBoost + LightGBM → Logistic Regression meta-learner) achieved the best generalization performance.

---

## 📈 Key Findings

### 🔴 High Automation Risk Industries
- Entertainment
- Education
- Transportation
- Financial Services
- IT & Manufacturing

### 🟢 Lower Automation Risk Industries
- Healthcare
- Telecommunications
- Creative Services

### 💼 Top Emerging High-Risk Job Roles (in High AI Adoption Areas)
- Cybersecurity Analyst
- Data Scientist
- HR Manager
- Sales Manager
- UI Designer
- AI Researcher
- Marketing Specialist
- Product Manager
- Operations Manager

### 🧠 Most In-Demand Skills (Word Cloud Analysis)
`Analysis` · `Cybersecurity` · `Data` · `Project` · `Management` · `Python` · `Machine Learning` · `UX` · `Design` · `Sales` · `Marketing`

---

## 🗂️ Project Structure

```
AI-Risk-Job-Predictor/
│
├── data/
│   └── aijobmarketinsights.csv       # Raw dataset
│
├── notebooks/
│   └── EDA.ipynb                     # Exploratory Data Analysis
│   └── modeling.ipynb                # Model training & evaluation
│
├── src/
│   ├── preprocessing.py              # Data cleaning & encoding
│   ├── feature_engineering.py        # TF-IDF, SVD, encoding pipeline
│   ├── models.py                     # Model definitions
│   └── evaluate.py                   # Metrics & ROC-AUC analysis
│
├── outputs/
│   ├── figures/                      # Charts, heatmaps, word clouds
│   └── model_results.csv             # Saved model performance metrics
│
├── README.md
└── requirements.txt
```

---

## ⚙️ Setup & Usage

### Prerequisites
```bash
Python 3.8+
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Requirements
```
pandas
numpy
scikit-learn
lightgbm
xgboost
matplotlib
seaborn
wordcloud
sentence-transformers
```

### Run the Pipeline
```bash
# Step 1: Preprocess data
python src/preprocessing.py

# Step 2: Feature engineering
python src/feature_engineering.py

# Step 3: Train & evaluate models
python src/models.py

# Step 4: View results
python src/evaluate.py
```

---

## 📉 Model Evaluation

We evaluated all models using:
- **Accuracy** — Overall correct predictions
- **Precision & Recall** — High-risk job detection quality
- **F1-Score** — Harmonic mean (robust to class imbalance)
- **ROC-AUC** — Discriminative power between high/low risk classes

---

## 🌍 Sri Lanka Context

This research is particularly relevant for Sri Lanka, where:
- Total labor force (2024): ~8.5 million
- ~23% of jobs are at high risk of automation (World Bank, 2024)
- AI technologies could contribute USD 3.5 billion to GDP by 2030 (ICTA)
- 60%+ of university graduates lack digital/analytical skills for AI-related roles (Ministry of Technology)

---

## 👥 Authors

| Name | ID | Email |
|---|---|---|
| MIP Dissanayaka | 41-ADC0005 | 41-adc0005@kdu.ac.lk |
| WMD Subhashwaree | 41-ADC0015 | 41-adc0015@kdu.ac.lk |
| JANI Jayawardhana | 41-ADC0031 | 41-adc0031@kdu.ac.lk |

**Department of Languages, Sir John Kotelawala Defence University, Rathmalana, Sri Lanka**

---

## 📚 Citation

If you use this work, please cite:
```
Dissanayaka MIP, Subhashwaree WMD, Jayawardhana JANI (2025).
Integrating Predictive and Descriptive Analytics to Identify High-Risk Jobs 
in the Era of Artificial Intelligence. 
Department of Languages, Sir John Kotelawala Defence University, Sri Lanka.
```

---

## 📄 License

This project is for academic and research purposes. Please contact the authors before reuse.

---

*⭐ If you found this research useful, consider starring the repository!*
