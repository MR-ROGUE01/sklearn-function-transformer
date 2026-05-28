# FunctionTransformer & ColumnTransformer — Feature Engineering on Titanic Dataset

A hands-on demonstration of sklearn's `FunctionTransformer` and `ColumnTransformer` for feature engineering, using the classic Titanic dataset to study how log transformation affects model performance.

---

## 📌 Overview

This project explores how applying mathematical transformations to numerical features impacts the accuracy of classification models. Using only `Age` and `Fare` as input features, we compare raw vs. transformed data across Logistic Regression and Decision Tree classifiers.

---

## 🗂️ Dataset

**Titanic — train.csv**  
Features used: `Age`, `Fare`, `Survived`

| Feature    | Description                        |
|------------|------------------------------------|
| `Age`      | Passenger age (177 missing values) |
| `Fare`     | Ticket fare paid                   |
| `Survived` | Target variable (0 = No, 1 = Yes)  |

Missing `Age` values are imputed with the column mean.

---

## 🔧 Workflow
---

## 📊 Results Summary

| Setup                              | Logistic Regression | Decision Tree |
|------------------------------------|---------------------|---------------|
| No transformation                  | 64.80%              | 67.60%        |
| Log transform (all features)       | 68.16%              | 68.16%        |
| Log transform (Fare only)          | 67.04%              | 67.60%        |
| Cross-val — log all (LR)           | **67.80%**          | 66.22%        |
| Cross-val — log all (DT)           | 67.80%              | 65.77%        |

> Log-transforming `Fare` (which is right-skewed) improves Logistic Regression performance, while Decision Tree is largely unaffected — as expected, since trees are invariant to monotonic transformations.

---

## 🧠 Key Concepts

- **`FunctionTransformer`** — Wraps any NumPy-compatible function (e.g., `np.log1p`, `lambda x: x**2`) into a sklearn-compatible transformer.
- **`ColumnTransformer`** — Applies different transformations to different columns, leaving the rest untouched (`remainder='passthrough'`).
- **`Pipeline`-ready** — Both transformers are fully compatible with sklearn Pipelines for production workflows.

---

## 📈 Visualizations

- Distribution plots and Q-Q plots before/after log transformation for `Age` and `Fare`
- Side-by-side comparison showing how log normalization pulls `Fare` closer to a normal distribution

---

## 🚀 How to Run

```bash
# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn scipy

# Launch the notebook
jupyter notebook Day_30.ipynb
```

Make sure `train.csv` is in the same directory as the notebook.

---

## 📁 Files

| File              | Description                          |
|-------------------|--------------------------------------|
| `Day_30.ipynb`    | Main notebook with full analysis     |
| `train.csv`       | Titanic training dataset             |

---

## 🏷️ Tags

`scikit-learn` `feature-engineering` `machine-learning` `titanic` `logistic-regression` `decision-tree` `python`

