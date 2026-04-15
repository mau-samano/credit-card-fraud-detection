# 💳 Credit Card Fraud Detection

## 📌 Overview

This project focuses on detecting fraudulent credit card transactions using machine learning techniques on a highly imbalanced dataset.

The objective is to build a robust model that maximizes fraud detection (recall) while maintaining a reasonable balance with precision to reduce false positives.

---

## 🎯 Business Problem

Credit card fraud results in significant financial losses.

In this context:
- **False Negatives (missed fraud)** → direct financial loss 💸
- **False Positives (false alarms)** → customer friction 😡

The challenge is to balance both.

---

## 📊 Dataset

- Source: Kaggle (Anonymized Credit Card Transactions)
- Features:
  - `V1–V28`: PCA-transformed variables
  - `Amount`: transaction amount
  - `Time`: elapsed time
- Target:
  - `Class` → 0 (legitimate), 1 (fraud)

⚠️ The dataset is highly imbalanced (~0.17% fraud cases)

Due to file size limitations, the dataset is not included in this repository.

Processed data is generated during pipeline execution.

You can download it from:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place the file in:

data/raw/creditcard.csv

---

## 🧠 Approach

### 1. Exploratory Data Analysis (EDA)
- Class imbalance analysis
- Distribution of transaction amounts
- Correlation analysis
- Identification of key modeling challenges

---

### 2. Feature Engineering
- Train-test split with stratification
- Handling class imbalance using SMOTE
- Scaling of `Amount` feature
- Data preparation for modeling

---

### 3. Modeling

Models evaluated:
- Logistic Regression (baseline)
- Random Forest (selected model)
- XGBoost (optional)

---

### 4. Evaluation

Evaluation metrics:
- Precision
- Recall
- F1-score
- ROC-AUC
- Precision-Recall curve

Advanced analysis:
- Confusion matrix
- Threshold tuning (critical for business optimization)

---

## 📊 Model Performance Visualization

![Confusion Matrix](reports/figures/confusion_matrix.png)

---

## 📈 Results

### 🔹 Random Forest (Selected Model)

- Recall: **0.83**
- Precision: **0.82**
- F1-score: **0.82**
- ROC-AUC: **0.96**

### 🔹 Key Insights

- Strong balance between fraud detection and false positives
- High discriminative power (ROC-AUC)
- Reliable performance across different thresholds

---

## 🔥 Threshold Tuning

Different thresholds allow adapting the model to business needs:

| Threshold | Recall | Precision | Behavior |
|----------|--------|----------|----------|
| 0.1 | 0.91 | 0.28 | Aggressive detection (many false positives) |
| 0.3 | 0.89 | 0.68 | Balanced detection |
| 0.5 | 0.83 | 0.82 | Stable and reliable |
| 0.7 | 0.81 | 0.93 | Conservative (few false positives) |

👉 Recommended range: **0.3 – 0.5**

---

## 🧠 Business Impact

- High recall reduces financial risk
- Controlled precision limits customer disruption
- Threshold tuning enables flexible deployment strategies

---

## 💾 Model Persistence

The final model is saved using `joblib`:

models/random_forest.pkl  
models/scaler.pkl  

---

## 📁 Project Structure

credit-card-fraud-detection/  
│  
├── configs/  
│   └── config.yaml  
│  
├── data/  
│   └── raw/  
│       └── creditcard.csv  
│  
├── notebooks/  
│   ├── 01_eda.ipynb  
│   ├── 02_feature_engineering.ipynb  
│   ├── 03_modeling.ipynb  
│   ├── 04_evaluation.ipynb  
│  
├── src/  
│   ├── data/  
│   │   └── load_data.py  
│   │  
│   ├── features/  
│   │   ├── preprocess.py  
│   │   └── imbalance.py  
│   │  
│   ├── models/  
│   │   ├── train.py  
│   │   ├── evaluate.py  
│   │   └── save.py  
│   │  
│   ├── reports/  
│   │   ├── plots.py  
│   │   └── metrics.py  
│   │  
│   └── pipeline/  
│       └── training_pipeline.py  
│  
├── models/  
│   ├── random_forest.pkl  
│   └── scaler.pkl  
│  
├── reports/  
│   ├── figures/  
│   │   ├── confusion_matrix.png  
│   │   ├── roc_curve.png  
│   │   └── pr_curve.png  
│   │  
│   └── metrics/  
│       └── metrics.json  
│  
├── requirements.txt  
└── README.md  

---

## 🚀 How to Run

# create environment  
python3 -m venv venv  
source venv/bin/activate  

# install dependencies  
pip install -r requirements.txt  

# run pipeline  
python -m src.pipeline.training_pipeline  

---

## 🔮 Future Improvements

- Perform hyperparameter tuning (Grid Search / Random Search)
- Explore cost-sensitive learning
- Apply advanced models such as XGBoost and LightGBM
- Implement feature importance analysis (SHAP)
- Build a real-time fraud detection API (FastAPI / Flask)
- Create a monitoring dashboard (Streamlit)
- Implement data drift detection and retraining strategies

---

## 🧠 Key Takeaways

- Handling class imbalance is critical in fraud detection problems
- Accuracy is not reliable for imbalanced datasets
- Recall is essential to minimize financial losses
- Precision helps reduce customer friction
- Threshold tuning aligns model performance with business needs
- Model evaluation must consider real-world impact

---

## 👨‍💻 Author

Mauricio Sámano  
Aspiring Data Analyst / Machine Learning Engineer  

- GitHub: https://github.com/mau-samano  
- LinkedIn: https://linkedin.com/in/mauricio-samano  