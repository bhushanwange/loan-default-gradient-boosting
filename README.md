# Loan Default Risk Prediction (Gradient Boosting vs. Random Forest)

A Jupyter Notebook comparing a hyperparameter-tuned `GradientBoostingClassifier` against a `RandomForestClassifier` baseline for predicting loan default risk[cite: 11].

## Steps Covered
1. Loaded the local loan dataset (`loan_default_data.csv`), imputed missing values, and one-hot encoded categorical variables[cite: 11].
2. Trained a baseline `RandomForestClassifier` and recorded accuracy, precision, and recall[cite: 11].
3. Tuned and trained a `GradientBoostingClassifier` using `GridSearchCV`[cite: 11].
4. Compared both models side by side across accuracy, precision, and recall[cite: 11].
5. Documented conclusions with comparative bar charts, feature importance plots, and Markdown summaries[cite: 11].

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn ipykernel