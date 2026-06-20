import streamlit as st
import pandas as pd
import joblib

# ======================================
# PAGE SETTINGS
# ======================================
st.set_page_config(
    page_title="Smart House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ======================================
# LOAD MODEL
# ======================================
try:
    model = joblib.load("src/house_price_model.pkl")
except:
    model = None

# ======================================
# CUSTOM CSS
# ======================================
st.markdown(
    """
    <style>

    .main {
        background-color: black;
    }

    .main-title {
        text-align: center;
        font-size: 48px;
        font-weight: bold;
        color: white;
        margin-bottom: 5px;
    }

    .sub-title {
        text-align: center;
        font-size: 20px;
        color: white;
        margin-bottom: 30px;
    }

    .card {
        background: linear-gradient(135deg,#ffffff,#f9fafb);
        padding: 25px;
        border-radius: 18px;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.08);
        margin-bottom: 20px;
    }

    .prediction-box {
        background: linear-gradient(135deg,#2563eb,#1d4ed8);
        padding: 30px;
        border-radius: 18px;
        text-align: center;
        color: white;
        font-size: 34px;
        font-weight: bold;
        margin-top: 20px;
    }

    .feature-title {
        font-size: 20px;
        font-weight: bold;
        color: white;
        margin-top: 10px;
    }

    .feature-desc {
        font-size: 18px;
        color: orange;
        margin-bottom: 10px;
    }

    .stButton>button {
        width: 100%;
        height: 60px;
        border-radius: 12px;
        font-size: 20px;
        font-weight: bold;
        background-color: green;
        color: white;
        border: none;
    }

    .stButton>button:hover {
        background-color: #1d4ed8;
        color: white;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ======================================
# HEADER
# ======================================
st.markdown('<div class="main-title">🏠 Smart House Price Predictor</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="sub-title">Enter simple house details below and our AI model will estimate the house price.</div>',
    unsafe_allow_html=True
)

# ======================================
# QUICK EXAMPLE
# ======================================
st.info(
    """
    ### Example

    If your house has:

    - 3 Bedrooms
    - 2 Bathrooms
    - 1 Garage
    - Medium Quality Interior
    - Built around 2010

    then enter those values below.

    The model will estimate the expected house price.
    """
)

# ======================================
# LAYOUT
# ======================================
left_col, right_col = st.columns([2,1])

# ======================================
# INPUT SECTION
# ======================================
with left_col:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("📋 Enter House Details")

    # Bedrooms
    st.markdown('<div class="feature-title">🛏️ Number of Bedrooms</div>', unsafe_allow_html=True)
    st.markdown('<div class="feature-desc">How many bedrooms does the house have?</div>', unsafe_allow_html=True)

    bedroom_abvgr = st.slider(
        "Bedrooms",
        1,
        10,
        3,
        label_visibility="collapsed"
    )

    # Bathrooms
    st.markdown('<div class="feature-title">🚿 Number of Bathrooms</div>', unsafe_allow_html=True)
    st.markdown('<div class="feature-desc">Total full bathrooms in the house.</div>', unsafe_allow_html=True)

    full_bath = st.slider(
        "Bathrooms",
        1,
        6,
        2,
        label_visibility="collapsed"
    )

    # Living Area
    st.markdown('<div class="feature-title">📐 House Size (Living Area)</div>', unsafe_allow_html=True)
    st.markdown('<div class="feature-desc">Approximate indoor living area in square feet.</div>', unsafe_allow_html=True)

    gr_liv_area = st.number_input(
        "Living Area",
        min_value=500,
        max_value=10000,
        value=1500,
        step=100,
        label_visibility="collapsed"
    )

    # Garage
    st.markdown('<div class="feature-title">🚗 Garage Capacity</div>', unsafe_allow_html=True)
    st.markdown('<div class="feature-desc">How many cars can fit in the garage?</div>', unsafe_allow_html=True)

    garage_cars = st.slider(
        "Garage",
        0,
        5,
        2,
        label_visibility="collapsed"
    )

    # Basement
    st.markdown('<div class="feature-title">🏚️ Basement Size</div>', unsafe_allow_html=True)
    st.markdown('<div class="feature-desc">Total basement size in square feet.</div>', unsafe_allow_html=True)

    total_bsmt_sf = st.number_input(
        "Basement",
        min_value=0,
        max_value=5000,
        value=800,
        step=100,
        label_visibility="collapsed"
    )

    # Year Built
    st.markdown('<div class="feature-title">📅 Year Built</div>', unsafe_allow_html=True)
    st.markdown('<div class="feature-desc">When was the house constructed?</div>', unsafe_allow_html=True)

    year_built = st.slider(
        "Year Built",
        1950,
        2026,
        2010,
        label_visibility="collapsed"
    )

    # Quality
    st.markdown('<div class="feature-title">✨ Overall House Quality</div>', unsafe_allow_html=True)
    st.markdown('<div class="feature-desc">Choose based on interior and construction quality.</div>', unsafe_allow_html=True)

    quality_option = st.selectbox(
        "Quality",
        [
            "Very Poor",
            "Poor",
            "Below Average",
            "Average",
            "Good",
            "Very Good",
            "Excellent"
        ],
        index=3,
        label_visibility="collapsed"
    )

    quality_mapping = {
        "Very Poor": 1,
        "Poor": 3,
        "Below Average": 4,
        "Average": 5,
        "Good": 6,
        "Very Good": 8,
        "Excellent": 10
    }

    overall_qual = quality_mapping[quality_option]

    # Land Area
    st.markdown('<div class="feature-title">🌳 Land Size</div>', unsafe_allow_html=True)
    st.markdown('<div class="feature-desc">Total land area around the house.</div>', unsafe_allow_html=True)

    lot_area = st.number_input(
        "Land Area",
        min_value=1000,
        max_value=100000,
        value=7000,
        step=500,
        label_visibility="collapsed"
    )

    st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# SIDE PANEL
# ======================================
with right_col:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("💡 Tips for Users")

    st.success(
        """
        You do NOT need exact measurements.

        Approximate values are enough.
        """
    )

    st.warning(
        """
        Bigger houses with:

        ✅ More bedrooms
        ✅ Better quality
        ✅ Larger area
        ✅ More bathrooms

        usually increase the predicted price.
        """
    )

    st.info(
        """
        ### Simple Guide

        - Small House → 800 to 1400 sq ft
        - Medium House → 1400 to 2500 sq ft
        - Large House → 2500+ sq ft
        """
    )

    st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# PREDICT BUTTON
# ======================================
predict_btn = st.button("🔍 Predict House Price")

# ======================================
# PREDICTION
# ======================================
if predict_btn:

    if model is None:
        st.error("❌ Model file not found. Train the model first.")

    else:

        input_data = pd.DataFrame({
            'OverallQual': [overall_qual],
            'GrLivArea': [gr_liv_area],
            'GarageCars': [garage_cars],
            'TotalBsmtSF': [total_bsmt_sf],
            'FullBath': [full_bath],
            'YearBuilt': [year_built],
            'BedroomAbvGr': [bedroom_abvgr],
            'LotArea': [lot_area]
        })

        try:
            prediction = model.predict(input_data)[0]

            st.markdown(
                f'''
                <div class="prediction-box">
                    Estimated House Price<br><br>
                    ${prediction:,.2f}
                </div>
                ''',
                unsafe_allow_html=True
            )

            st.balloons()

        except Exception as e:
            st.error(f"Prediction Error: {e}")

# ======================================
# FOOTER
# ======================================
st.markdown("---")
st.caption("AI Powered House Price Prediction System")