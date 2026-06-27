# Bank Marketing Prediction Using Decision Tree Classifier

## Overview

This project builds a **Decision Tree Classification model** to predict whether a bank customer will subscribe to a term deposit based on demographic, financial, and marketing-related attributes.

**Dataset:** UCI Bank Marketing Dataset (`bank-additional-full.csv`)  
**Target Variable:** `y` — whether the customer subscribed (`yes` / `no`)

---

## Problem Statement

Banks run telemarketing campaigns to promote term deposit subscriptions. The goal is to predict which customers are likely to subscribe, enabling the bank to focus its outreach more effectively and reduce campaign costs.

---

## Project Structure

```
├── Decision_Tree_Classifier_Bank_Marketing.ipynb   # Main notebook
├── bank-additional-full.csv                        # Dataset (semicolon-separated)
├── target_distribution.png                         # EDA plot
├── job_distribution.png                            # EDA plot
├── age_distribution.png                            # EDA plot
├── duration_boxplot.png                            # EDA plot
├── correlation_heatmap.png                         # EDA plot
├── confusion_matrix.png                            # Model evaluation plot
└── README.md
```

---

## Workflow

### 1. Data Loading & Understanding
- Loaded the dataset using `pandas` with `;` as separator
- Checked shape, data types, null values, duplicates, and summary statistics

### 2. Data Cleaning
- Removed duplicate rows
- Dropped the `default` column — ~79% of its values were `unknown`, making it uninformative
- Replaced `unknown` values in `job`, `marital`, `education`, `housing`, and `loan` columns with the **mode** of each column

### 3. Exploratory Data Analysis (EDA)
- **Target variable distribution** — visualized class imbalance between `yes` and `no`
- **Job distribution** — count plot across job categories
- **Age distribution** — histogram with KDE
- **Call duration boxplot** — outlier detection
- **Correlation heatmap** — identified relationships among numerical features

### 4. Outlier Handling
- Used IQR method to detect outliers in numerical columns
- Outliers were **retained** — Decision Trees are inherently robust to extreme values

### 5. Feature Encoding
- **Target variable (`y`):** Label encoded (`yes → 1`, `no → 0`)
- **Categorical features:** One-hot encoded using `pd.get_dummies()` with `drop_first=True`

### 6. Class Imbalance Handling
- Applied **SMOTE (Synthetic Minority Over-sampling Technique)** on the training set to balance the target classes

### 7. Model Training
- Split data: **80% train / 20% test**
- Trained a `DecisionTreeClassifier` (scikit-learn) on the SMOTE-resampled training data

### 8. Model Evaluation
- **Accuracy Score**
- **Confusion Matrix** (visualized as heatmap)
- **Classification Report** (Precision, Recall, F1-Score)
- **Feature Importance** — top 10 most influential features printed

### 9. Tree Visualization
- Visualized the decision tree up to depth 2 for interpretability

---

## Libraries Used

| Library | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `matplotlib` / `seaborn` | Data visualization |
| `scikit-learn` | Model building and evaluation |
| `imbalanced-learn` | SMOTE for class imbalance |

---

## Key Findings

- The `default` column was dropped due to ~79% unknown values
- Outliers were retained as Decision Trees are not sensitive to them
- Multicollinearity among economic indicators was not a concern — Decision Trees are unaffected by it
- SMOTE improved training balance and model recall for the minority class (`yes`)

---

## How to Run

1. Clone the repository and navigate to the project folder
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
   ```
3. Place `bank-additional-full.csv` in the same directory as the notebook
4. Open and run the notebook:
   ```bash
   jupyter notebook Decision_Tree_Classifier_Bank_Marketing.ipynb
   ```

---

## Results

The model was evaluated on the held-out test set using accuracy, confusion matrix, and a full classification report. Feature importance analysis highlighted the most predictive attributes for customer subscription behavior.

---

## Conclusion

This project demonstrates a complete ML pipeline — from raw data ingestion and cleaning, through EDA and feature engineering, to model training, evaluation, and visualization — using a Decision Tree classifier on the UCI Bank Marketing dataset.
