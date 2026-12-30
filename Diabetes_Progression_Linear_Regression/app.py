from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

BASE = Path(__file__).parent
TARGET = "disease_progression_score"

st.set_page_config(page_title="Diabetes Progression Predictor", page_icon="🩺")


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "Diabetes_Progression_Dataset.csv")


@st.cache_resource
def load_models():
    return (joblib.load(BASE / "simple_linear_regression_bmi.pkl"),
            joblib.load(BASE / "multiple_linear_regression.pkl"))


df = load_data()
slr, mlr = load_models()
features = list(mlr.feature_names_in_)

st.title("🩺 Diabetes Progression Predictor")
st.warning("Educational use only. Not for medical decisions.")

predict_tab, perf_tab, data_tab = st.tabs(["Predict", "Model performance", "Dataset"])

with predict_tab:
    choice = st.selectbox("Start from a patient record", df["patient_id"])
    row = df[df["patient_id"] == choice].iloc[0]
    st.caption("Inputs are standardized values, not clinical units.")

    values = {}
    cols = st.columns(2)
    for i, f in enumerate(features):
        key = f"{choice}_{f}"
        with cols[i % 2]:
            if f == "sex":
                options = sorted(df[f].unique())
                values[f] = st.selectbox(f, options, index=options.index(row[f]),
                                         format_func=lambda v: f"{v:.4f}", key=key)
            else:
                values[f] = st.slider(f, float(df[f].min()), float(df[f].max()),
                                      float(row[f]), step=0.001, format="%.3f", key=key)

    record = pd.DataFrame([values])[features]
    a, b = st.columns(2)
    a.metric("Simple LR (BMI only)", f"{slr.predict(record[['bmi']])[0]:.1f}")
    b.metric("Multiple LR (10 features)", f"{mlr.predict(record)[0]:.1f}")
    st.caption(f"Recorded score for {choice}: {row[TARGET]:.0f}")

with perf_tab:
    _, X_test, _, y_test = train_test_split(
        df[features], df[TARGET], test_size=0.20, random_state=42)
    preds = {"Simple LR": slr.predict(X_test[["bmi"]]),
             "Multiple LR": mlr.predict(X_test)}
    st.dataframe(pd.DataFrame({
        name: {"MAE": mean_absolute_error(y_test, p),
               "RMSE": root_mean_squared_error(y_test, p),
               "R²": r2_score(y_test, p)}
        for name, p in preds.items()}).T.round(3))
    st.subheader("Actual vs predicted (Multiple LR)")
    st.scatter_chart(pd.DataFrame({"Actual": y_test.values, "Predicted": preds["Multiple LR"]}),
                     x="Actual", y="Predicted")

with data_tab:
    st.write(f"{len(df)} rows")
    st.dataframe(df)
