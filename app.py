import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="SmartPredict Maintenance", layout="wide")

st.title("⚙️ SmartPredict Maintenance Dashboard")

# ---------------- PATHS ----------------
MODEL_PATH = "models/predictive_maintenance_model.h5"
SCALER_PATH = "models/scaler.pkl"
DATA_PATH = "data/processed/train_features.csv"
METRICS_PATH = "models/metrics.pkl"

# ---------------- SAFE LOAD FUNCTIONS ----------------
@st.cache_resource
def load_model_safe():
    try:
        from tensorflow.keras.models import load_model

        if not os.path.exists(MODEL_PATH):
            st.error("❌ Model file NOT found")
            return None

        return load_model(MODEL_PATH)

    except Exception as e:
        st.error(f"❌ Model loading failed: {e}")
        return None


@st.cache_resource
def load_scaler_safe():
    try:
        if not os.path.exists(SCALER_PATH):
            st.error("❌ Scaler file NOT found")
            return None

        return joblib.load(SCALER_PATH)

    except Exception as e:
        st.error(f"❌ Scaler loading failed: {e}")
        return None


@st.cache_data
def load_data_safe():
    try:
        if not os.path.exists(DATA_PATH):
            st.error("❌ Data file NOT found")
            return None

        df = pd.read_csv(DATA_PATH)
        return df.select_dtypes(include=["int64", "float64"])

    except Exception as e:
        st.error(f"❌ Data loading failed: {e}")
        return None


@st.cache_resource
def load_metrics_safe():
    try:
        if not os.path.exists(METRICS_PATH):
            st.warning("⚠️ Metrics file not found")
            return None

        return joblib.load(METRICS_PATH)

    except Exception as e:
        st.warning(f"⚠️ Metrics loading failed: {e}")
        return None


# ---------------- LOAD EVERYTHING ----------------
model = load_model_safe()
scaler = load_scaler_safe()
feature_df = load_data_safe()
metrics = load_metrics_safe()

# ---------------- CHECK ----------------
if model is None or scaler is None or feature_df is None:
    st.warning("⚠️ App loaded but model/data missing. Showing demo mode.")
    st.stop()

# ---------------- UI ----------------
st.success("✅ All files loaded successfully!")

st.subheader("Sample Data")
sample = feature_df.sample(min(5, len(feature_df)))
st.dataframe(sample)

# ---------------- PREDICTION ----------------
try:
    sample_scaled = scaler.transform(sample)
    preds = model.predict(sample_scaled)

    st.subheader("Prediction Results")
    st.write(preds)

except Exception as e:
    st.error(f"❌ Prediction failed: {e}")