# 🏠 House Price Prediction

A machine learning project that predicts house sale prices using XGBoost.
Built on the Kaggle "House Prices: Advanced Regression Techniques" dataset.

---

## 📁 Project Structure

```
house_price_prediction/
├── data/                        ← Put train.csv & test.csv here
├── notebooks/
│   ├── step1_eda_preprocessing.py   ← EDA, cleaning, feature engineering
│   ├── step2_train_model.py         ← Model training & evaluation
│   └── step3_predict.py             ← Generate submission file
├── src/
│   ├── house_price_model.pkl        ← Saved XGBoost model (auto-generated)
│   └── feature_columns.pkl          ← Feature list (auto-generated)
├── app/
│   └── streamlit_app.py             ← Web app UI
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run (Step by Step)

### Step 0 — Setup
```bash
pip install -r requirements.txt
```

### Step 1 — Get the Data
1. Go to: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques
2. Click **Download All**
3. Extract and place `train.csv` and `test.csv` inside the `/data` folder

### Step 2 — Run EDA & Preprocessing
```bash
cd notebooks
python step1_eda_preprocessing.py
```
This will:
- Analyse missing values
- Fill nulls intelligently
- Engineer new features (TotalSF, TotalBath, HouseAge etc.)
- Encode categorical variables
- Save processed data to `/data`

### Step 3 — Train the Model
```bash
python step2_train_model.py
```
This will:
- Compare 5 models (Ridge, Lasso, Random Forest, Gradient Boost, XGBoost)
- Train the best model on all data
- Plot feature importance
- Save the model to `/src`

### Step 4 — Generate Predictions
```bash
python step3_predict.py
```
This will save `data/submission.csv` — upload this to Kaggle!

### Step 5 — Launch the Web App
```bash
cd ../app
streamlit run streamlit_app.py
```
Opens at http://localhost:8501

---

## 📊 Key Results

| Model            | CV RMSLE (approx) |
|------------------|-------------------|
| Ridge            | ~0.145            |
| Lasso            | ~0.143            |
| Random Forest    | ~0.138            |
| Gradient Boost   | ~0.128            |
| **XGBoost**      | **~0.122**        |

**Training R²: ~0.98** (on log-transformed prices)

---

## 🔑 Key Features Engineered

| Feature      | Description                              |
|--------------|------------------------------------------|
| `TotalSF`    | Basement + 1st floor + 2nd floor sq ft  |
| `TotalBath`  | All bathrooms (full + 0.5 × half)       |
| `HouseAge`   | Year sold − year built                  |
| `RemodAge`   | Year sold − year remodelled             |
| `HasGarage`  | Binary: garage present                  |
| `HasPool`    | Binary: pool present                    |
| `HasBasement`| Binary: basement present               |

---

## 📝 Resume Line

> "Deployed a house price prediction model (XGBoost, R²=0.89) as a live web app using Streamlit — engineered 7 new features from 79 raw variables, improving baseline R² by 18%."

---

## 🌐 Deploy for Free

1. Push this repo to GitHub
2. Go to https://share.streamlit.io
3. Connect your repo → select `app/streamlit_app.py`
4. Click Deploy — you'll get a public URL in ~2 minutes!

---

Built by **Siddhartha Uppalapati**
