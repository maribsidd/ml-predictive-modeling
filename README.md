# 🤖 Predictive Modeling Using Machine Learning

> **Internship Task 2** | Due: 15 Jun 2026  
> Skills: Supervised Learning · Model Evaluation · Confusion Matrix · ROC Curve · Feature Importance

---

## 📌 Project Overview

This project builds a **binary classification model** to predict **employee attrition** (whether an employee will leave the company). Three algorithms are trained and compared:

| Algorithm | Type |
|-----------|------|
| Logistic Regression | Linear, probabilistic |
| Decision Tree | Rule-based, interpretable |
| Random Forest | Ensemble, high accuracy |

---

## 🗂️ Project Structure

```
ml_project/
│
├── data/
│   └── employee_data.csv          # Raw dataset (100 rows, 11 features)
│
├── scripts/
│   ├── preprocess.py              # Encode, scale, train/test split
│   ├── train_models.py            # Train all 3 models + metrics
│   └── visualize_results.py       # Charts: confusion matrix, ROC, etc.
│
├── models/                        # Auto-generated pickle files
│   ├── preprocessed_data.pkl
│   └── trained_models.pkl
│
├── outputs/                       # Auto-generated charts
│   ├── chart1_confusion_matrices.png
│   ├── chart2_roc_curves.png
│   ├── chart3_feature_importance.png
│   ├── chart4_model_comparison.png
│   └── chart5_dt_depth_vs_accuracy.png
│
├── main.py                        # ▶ Run the full pipeline
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Run

```bash
# 1. Clone repo
git clone https://github.com/YOUR_USERNAME/ml-predictive-modeling.git
cd ml-predictive-modeling

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python main.py
```

---

## 🧹 Preprocessing Steps

| Step | Action |
|------|--------|
| Label Encoding | Convert `Department`, `OverTime` to numbers |
| Train/Test Split | 80% train, 20% test (stratified) |
| Feature Scaling | StandardScaler — zero mean, unit variance |

---

## 📊 Visualizations

| Chart | What It Shows |
|-------|--------------|
| **Confusion Matrix** | TP, TN, FP, FN for each model |
| **ROC Curve** | True vs False positive tradeoff + AUC score |
| **Feature Importance** | Which features drive predictions most (Random Forest) |
| **Model Comparison** | Accuracy & AUC side-by-side bar chart |
| **Depth vs Accuracy** | Overfitting analysis for Decision Tree |

---

## 🔑 Key Concepts Learned

- **Supervised Learning** — training on labeled data to predict outcomes
- **Train/Test Split** — evaluate on unseen data to measure real performance
- **Confusion Matrix** — understand types of errors (false positives vs false negatives)
- **ROC-AUC Score** — measure model's ability to distinguish classes
- **Feature Importance** — interpret which inputs matter most to the model
- **Overfitting** — how tree depth affects generalization (chart 5)

---

## 📈 Dataset Description

**Target:** `Attrition` (1 = employee left, 0 = stayed)

| Feature | Description |
|---------|-------------|
| Age | Employee age |
| Department | Sales / Research |
| Salary | Monthly salary |
| YearsAtCompany | Tenure |
| DistanceFromHome | Commute distance |
| OverTime | Yes / No |
| JobSatisfaction | Score 1–4 |
| WorkLifeBalance | Score 1–4 |
| NumCompaniesWorked | Career history |
| TrainingTimesLastYear | Trainings attended |

---

## 👤 Author

**[Your Name]** | Learning Intern | June 2026
