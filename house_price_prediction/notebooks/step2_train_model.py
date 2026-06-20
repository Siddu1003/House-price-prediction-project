# ============================================================
# STEP 2: Model Training, Evaluation & Saving
# House Price Prediction Project
# ============================================================
# Run AFTER step1_eda_preprocessing.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

# ── 1. Load Processed Data ────────────────────────────────────
X_train = pd.read_csv('data/X_train.csv')
y_train = pd.read_csv('data/y_train.csv').squeeze()

print(f"X_train: {X_train.shape}")
print(f"y_train: {y_train.shape}")

# ── 2. Define Cross-Validation Setup ─────────────────────────
kf = KFold(n_splits=5, shuffle=True, random_state=42)

def rmsle_cv(model, X, y):
    """Root Mean Squared Log Error via cross-validation."""
    scores = cross_val_score(model, X, y,
                             scoring='neg_mean_squared_error',
                             cv=kf)
    return np.sqrt(-scores)

# ── 3. Train & Compare Models ─────────────────────────────────
print("\n── Training models (5-fold CV) ──")

models = {
    'Ridge':            Ridge(alpha=10),
    'Lasso':            Lasso(alpha=0.0005, max_iter=10000),
    'Random Forest':    RandomForestRegressor(n_estimators=300, max_depth=15,
                                              min_samples_split=5, random_state=42, n_jobs=-1),
    'Gradient Boost':   GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                                   max_depth=4, random_state=42),
    'XGBoost':          XGBRegressor(n_estimators=500, learning_rate=0.05,
                                      max_depth=4, subsample=0.8,
                                      colsample_bytree=0.8, random_state=42,
                                      verbosity=0)
}

results = {}
for name, model in models.items():
    scores = rmsle_cv(model, X_train, y_train)
    results[name] = scores
    print(f"  {name:<20}  RMSLE: {scores.mean():.4f} ± {scores.std():.4f}")

# ── 4. Plot Model Comparison ──────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
names  = list(results.keys())
means  = [results[n].mean() for n in names]
stds   = [results[n].std()  for n in names]
colors = ['#1D9E75' if m == min(means) else '#AFA9EC' for m in means]

bars = ax.barh(names, means, xerr=stds, color=colors, edgecolor='white', height=0.6)
ax.set_xlabel('RMSLE (lower is better)')
ax.set_title('Model Comparison — 5-Fold Cross Validation')
for bar, mean in zip(bars, means):
    ax.text(mean + 0.001, bar.get_y() + bar.get_height()/2,
            f'{mean:.4f}', va='center', fontsize=11)
plt.tight_layout()
plt.savefig('data/model_comparison.png', dpi=120)
plt.show()
print("Saved: model_comparison.png")

# ── 5. Train Best Model on Full Data ─────────────────────────
# XGBoost typically wins — train final version on all training data
print("\n── Training final XGBoost model on full dataset ──")
best_model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0
)
best_model.fit(X_train, y_train)

# Training metrics
train_preds = best_model.predict(X_train)
train_r2    = r2_score(y_train, train_preds)
train_rmsle = np.sqrt(mean_squared_error(y_train, train_preds))
print(f"  Training R²:    {train_r2:.4f}")
print(f"  Training RMSLE: {train_rmsle:.4f}")

# ── 6. Feature Importance ─────────────────────────────────────
importance_df = pd.DataFrame({
    'feature':    X_train.columns,
    'importance': best_model.feature_importances_
}).sort_values('importance', ascending=False).head(20)

fig, ax = plt.subplots(figsize=(10, 8))
ax.barh(importance_df['feature'][::-1], importance_df['importance'][::-1],
        color='#534AB7', edgecolor='white')
ax.set_xlabel('Feature Importance Score')
ax.set_title('Top 20 Most Important Features (XGBoost)')
plt.tight_layout()
plt.savefig('data/feature_importance.png', dpi=120)
plt.show()
print("Saved: feature_importance.png")

print("\nTop 10 features:")
print(importance_df[['feature', 'importance']].head(10).to_string(index=False))

# ── 7. Actual vs Predicted Plot ───────────────────────────────
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(y_train, train_preds, alpha=0.4, color='#1D9E75', s=15)
mn, mx = y_train.min(), y_train.max()
ax.plot([mn, mx], [mn, mx], 'r--', lw=1.5, label='Perfect prediction')
ax.set_xlabel('Actual Log(SalePrice)')
ax.set_ylabel('Predicted Log(SalePrice)')
ax.set_title(f'Actual vs Predicted  |  R² = {train_r2:.4f}')
ax.legend()
plt.tight_layout()
plt.savefig('data/actual_vs_predicted.png', dpi=120)
plt.show()
print("Saved: actual_vs_predicted.png")

# ── 8. Save Model & Feature List ─────────────────────────────
os.makedirs('src', exist_ok=True)
joblib.dump(best_model,          'src/house_price_model.pkl')
joblib.dump(X_train.columns.tolist(), 'src/feature_columns.pkl')

print("\n── Saved ──")
print("src/house_price_model.pkl")
print("src/feature_columns.pkl")
print("\nStep 2 complete! Move to step3_predict.py to test predictions.")
