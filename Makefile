PYTHON ?= python

DATA_FILE = data/loan_data.csv

.PHONY: data notebook train clean

# Generate the synthetic dataset
data:
	@echo "Generating synthetic data..."
	$(PYTHON) data/generate_synthetic_data.py

# Launch the Jupyter notebook for interactive analysis
notebook:
	@echo "Starting Jupyter notebook..."
	$(PYTHON) -m notebook notebooks/pd_modeling.ipynb

# Train models from the command line (using default hyper‑parameters)
train: data
	@echo "Training models..."
	$(PYTHON) - <<'PY'
import pandas as pd
from src import data_processing, model_training

# Load data
df = pd.read_csv('data/loan_data.csv')
features = ['credit_score', 'annual_income', 'debt_to_income', 'loan_term']
y = df['default']

# Compute WOE for each continuous feature
X_woe = pd.DataFrame()
for feature in features:
    woe_mapping, iv, table = data_processing.calculate_woe_iv(df, feature)
    X_woe[feature] = data_processing.apply_woe_transformation(df, feature, woe_mapping)

# Train logistic regression and save ROC
results_lr = model_training.train_logistic_regression(
    X_woe, y, save_roc_path='images/roc_curve_lr.png'
)
print(f"Logistic Regression AUC: {results_lr.auc:.3f}, Gini: {results_lr.gini:.3f}")

# Train XGBoost and save ROC & feature importance
results_xgb = model_training.train_xgboost_classifier(
    X_woe, y,
    save_roc_path='images/roc_curve_xgb.png',
    save_feature_importance_path='images/feature_importance_xgb.png'
)
print(f"XGBoost AUC: {results_xgb.auc:.3f}, Gini: {results_xgb.gini:.3f}")

PY

clean:
	@echo "Removing generated files..."
	rm -f $(DATA_FILE)
	rm -rf images/*.png