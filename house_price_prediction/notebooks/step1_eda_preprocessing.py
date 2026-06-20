# ============================================================
# STEP 1: Exploratory Data Analysis & Preprocessing
# House Price Prediction Project
# ============================================================
# Run this after downloading the dataset from Kaggle:
# https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques
# Place train.csv and test.csv inside the /data folder.
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load Data ─────────────────────────────────────────────
train = pd.read_csv('data/train.csv')
test  = pd.read_csv('data/test.csv')

print(f"Train shape: {train.shape}")
print(f"Test shape:  {test.shape}")
print("\nFirst 5 rows:")
print(train.head())

# ── 2. Understand Target Variable ────────────────────────────
print("\n── SalePrice Stats ──")
print(train['SalePrice'].describe())

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Original distribution
axes[0].hist(train['SalePrice'], bins=50, color='#1D9E75', edgecolor='white')
axes[0].set_title('SalePrice Distribution (Original)')
axes[0].set_xlabel('Price')

# Log-transformed (more normal → better for regression)
axes[1].hist(np.log1p(train['SalePrice']), bins=50, color='#534AB7', edgecolor='white')
axes[1].set_title('SalePrice Distribution (Log-transformed)')
axes[1].set_xlabel('Log(Price)')

plt.tight_layout()
plt.savefig('data/target_distribution.png', dpi=120)
plt.show()
print("Saved: target_distribution.png")

# ── 3. Missing Value Analysis ─────────────────────────────────
all_data = pd.concat([train.drop('SalePrice', axis=1), test], axis=0)
all_data.reset_index(drop=True, inplace=True)

missing = all_data.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
missing_pct = (missing / len(all_data) * 100).round(2)

missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
print(f"\n── Top 20 columns with missing values ──")
print(missing_df.head(20))

# ── 4. Fill Missing Values ────────────────────────────────────

# Columns where NA means "None" (feature doesn't exist for that house)
none_cols = [
    'PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu',
    'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
    'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
    'MasVnrType', 'MSSubClass'
]
for col in none_cols:
    if col in all_data.columns:
        all_data[col] = all_data[col].fillna('None')

# Columns where NA means 0
zero_cols = [
    'GarageYrBlt', 'GarageArea', 'GarageCars',
    'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
    'BsmtFullBath', 'BsmtHalfBath', 'MasVnrArea'
]
for col in zero_cols:
    if col in all_data.columns:
        all_data[col] = all_data[col].fillna(0)

# Fill with mode (most frequent value)
mode_cols = ['MSZoning', 'Electrical', 'KitchenQual', 'Exterior1st',
             'Exterior2nd', 'SaleType', 'Functional', 'Utilities']
for col in mode_cols:
    if col in all_data.columns:
        all_data[col] = all_data[col].fillna(all_data[col].mode()[0])

# LotFrontage: fill with median per neighborhood
all_data['LotFrontage'] = all_data.groupby('Neighborhood')['LotFrontage'].transform(
    lambda x: x.fillna(x.median())
)

print(f"\nRemaining missing values: {all_data.isnull().sum().sum()}")

# ── 5. Feature Engineering ────────────────────────────────────

# Total square footage (one of the strongest predictors)
all_data['TotalSF'] = (
    all_data['TotalBsmtSF'] +
    all_data['1stFlrSF'] +
    all_data['2ndFlrSF']
)

# Total bathrooms
all_data['TotalBath'] = (
    all_data['FullBath'] +
    all_data['HalfBath'] * 0.5 +
    all_data['BsmtFullBath'] +
    all_data['BsmtHalfBath'] * 0.5
)

# Age of house at time of sale
all_data['HouseAge']  = all_data['YrSold'] - all_data['YearBuilt']
all_data['RemodAge']  = all_data['YrSold'] - all_data['YearRemodAdd']

# Does it have a garage / pool / basement?
all_data['HasGarage']   = (all_data['GarageArea'] > 0).astype(int)
all_data['HasPool']     = (all_data['PoolArea'] > 0).astype(int)
all_data['HasBasement'] = (all_data['TotalBsmtSF'] > 0).astype(int)

print("\n── New features created ──")
new_feats = ['TotalSF', 'TotalBath', 'HouseAge', 'RemodAge',
             'HasGarage', 'HasPool', 'HasBasement']
print(all_data[new_feats].describe())

# ── 6. Encode Categorical Variables ──────────────────────────
from sklearn.preprocessing import LabelEncoder

# Ordinal mapping for quality columns (text → number)
quality_map = {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}
qual_cols = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond',
             'HeatingQC', 'KitchenQual', 'FireplaceQu',
             'GarageQual', 'GarageCond', 'PoolQC']
for col in qual_cols:
    if col in all_data.columns:
        all_data[col] = all_data[col].map(quality_map).fillna(0)

# Label encode remaining categoricals
cat_cols = all_data.select_dtypes(include=['object']).columns.tolist()
le = LabelEncoder()
for col in cat_cols:
    all_data[col] = le.fit_transform(all_data[col].astype(str))

print(f"\nCategorical columns encoded: {len(cat_cols)}")
print(f"Final shape: {all_data.shape}")

# ── 7. Correlation Heatmap (Top Features) ────────────────────
train_processed = all_data.iloc[:len(train)].copy()
train_processed['SalePrice'] = train['SalePrice'].values

top_corr_cols = train_processed.corr()['SalePrice'].abs().sort_values(ascending=False).head(16).index
plt.figure(figsize=(12, 10))
sns.heatmap(train_processed[top_corr_cols].corr(), annot=True, fmt='.2f',
            cmap='RdYlGn', linewidths=0.5)
plt.title('Top 15 Features Correlated with SalePrice')
plt.tight_layout()
plt.savefig('data/correlation_heatmap.png', dpi=120)
plt.show()
print("Saved: correlation_heatmap.png")

# ── 8. Save Processed Data ───────────────────────────────────
train_len = len(train)
X_train = all_data.iloc[:train_len].copy()
X_test  = all_data.iloc[train_len:].copy()
y_train = np.log1p(train['SalePrice'])   # log-transform target

X_train.to_csv('data/X_train.csv', index=False)
X_test.to_csv('data/X_test.csv',   index=False)
y_train.to_csv('data/y_train.csv', index=False)

print("\n── Saved ──")
print("data/X_train.csv")
print("data/X_test.csv")
print("data/y_train.csv")
print("\nStep 1 complete! Move to step2_train_model.py")
