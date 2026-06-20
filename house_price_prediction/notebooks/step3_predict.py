# ============================================================
# STEP 3: Generate Predictions & Kaggle Submission File
# House Price Prediction Project
# ============================================================
# Run AFTER step2_train_model.py
# ============================================================

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load Model & Test Data ─────────────────────────────────
model    = joblib.load('src/house_price_model.pkl')
feat_cols = joblib.load('src/feature_columns.pkl')

X_test   = pd.read_csv('data/X_test.csv')
test_raw = pd.read_csv('data/test.csv')   # for the Id column

# Ensure test has same columns as training
X_test = X_test[feat_cols]

print(f"Model loaded. Features: {len(feat_cols)}")
print(f"Test set: {X_test.shape}")

# ── 2. Predict ────────────────────────────────────────────────
# Model was trained on log1p(SalePrice) → reverse with expm1
log_preds = model.predict(X_test)
preds     = np.expm1(log_preds)

print(f"\nPrediction stats:")
print(f"  Min:  ${preds.min():,.0f}")
print(f"  Max:  ${preds.max():,.0f}")
print(f"  Mean: ${preds.mean():,.0f}")

# ── 3. Sample Predictions ─────────────────────────────────────
sample = pd.DataFrame({
    'Id':            test_raw['Id'].values[:10],
    'Predicted_Price': [f"${p:,.0f}" for p in preds[:10]]
})
print("\nSample predictions:")
print(sample.to_string(index=False))

# ── 4. Create Kaggle Submission File ─────────────────────────
submission = pd.DataFrame({
    'Id':        test_raw['Id'],
    'SalePrice': preds
})
submission.to_csv('data/submission.csv', index=False)
print("\nSaved: data/submission.csv")
print("Upload this file to Kaggle to see your public leaderboard score!")

# ── 5. Quick Sanity Check ─────────────────────────────────────
print(f"\nSubmission shape: {submission.shape}")
print(f"Any nulls: {submission.isnull().sum().sum()}")
print(f"\nStep 3 complete!")
print("Next step: run app/streamlit_app.py to launch the web app.")
