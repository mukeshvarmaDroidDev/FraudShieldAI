from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from models.supervised.evaluate import evaluate_models
from models.supervised.predict import predict_transactions
from models.supervised.train import train_models

st.set_page_config(page_title="FraudShield AI - Supervised Test UI", layout="wide")
st.title("FraudShield AI — Supervised Model Live Test UI")
st.caption("Interactive sandbox to train, tune threshold, and score real-time transactions.")


@st.cache_resource
def get_trained_models(n_samples: int, fraud_ratio: float, random_state: int):
    rng = np.random.default_rng(random_state)
    n_fraud = max(2, int(n_samples * fraud_ratio))
    n_legit = max(4, n_samples - n_fraud)

    legit = rng.normal(loc=[20.0, 1.0], scale=[5.0, 0.35], size=(n_legit, 2))
    fraud = rng.normal(loc=[150.0, 9.0], scale=[18.0, 1.5], size=(n_fraud, 2))

    X_train = pd.DataFrame(np.vstack([legit, fraud]), columns=["amount", "velocity"])
    y_train = pd.Series([0] * n_legit + [1] * n_fraud, name="is_fraud")

    legit_val = rng.normal(loc=[20.0, 1.0], scale=[5.0, 0.35], size=(20, 2))
    fraud_val = rng.normal(loc=[150.0, 9.0], scale=[18.0, 1.5], size=(5, 2))
    X_val = pd.DataFrame(np.vstack([legit_val, fraud_val]), columns=["amount", "velocity"])
    y_val = pd.Series([0] * 20 + [1] * 5, name="is_fraud")

    models = train_models(
        X_train,
        y_train,
        config={"random_state": random_state, "rf_n_estimators": 50},
    )
    return models, X_val, y_val


# --- Sidebar Controls ---
st.sidebar.header("Model & Threshold Settings")
threshold = st.sidebar.slider("Fraud Decision Threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.05)
n_samples = st.sidebar.slider("Synthetic Training Rows", min_value=30, max_value=300, value=80, step=10)
fraud_ratio = st.sidebar.slider("Fraud Ratio", min_value=0.05, max_value=0.40, value=0.20, step=0.05)

models, X_val, y_val = get_trained_models(n_samples, fraud_ratio, random_state=42)
model_name = st.sidebar.selectbox("Select Model", options=list(models.keys()))
selected_model = models[model_name]

# --- Real-Time Single Transaction Tester ---
st.subheader("1. Real-Time Single Transaction Scorer")
col1, col2, col3 = st.columns(3)

with col1:
    amount = st.number_input("Transaction Amount ($)", min_value=0.0, max_value=10000.0, value=165.0, step=5.0)
with col2:
    velocity = st.number_input("Tx Velocity (tx/hr)", min_value=0.0, max_value=100.0, value=9.2, step=0.5)
with col3:
    st.markdown("<br>", unsafe_allow_html=True)
    st.button("Score Transaction", type="primary")

tx_df = pd.DataFrame([[amount, velocity]], columns=["amount", "velocity"])
pred_df = predict_transactions(selected_model, tx_df, threshold=threshold)
prob = float(pred_df["fraud_probability"].iloc[0])
label = int(pred_df["predicted_label"].iloc[0])

m1, m2, m3 = st.columns(3)
m1.metric("Fraud Probability", f"{prob:.2%}")
m2.metric("Active Threshold", f"{threshold:.2f}")
m3.metric("Decision", "FRAUD (1)" if label == 1 else "LEGIT (0)")

if label == 1:
    st.error(f"Flagged as FRAUD ({prob:.2%} >= {threshold:.2f})")
else:
    st.success(f"Cleared as LEGIT ({prob:.2%} < {threshold:.2f})")

# --- Validation Metrics & Batch CSV Tester ---
st.divider()
st.subheader("2. Validation Metrics at Current Threshold")
metrics = evaluate_models(models, X_val, y_val, threshold=threshold)[model_name]
mc1, mc2, mc3, mc4 = st.columns(4)
mc1.metric("Precision", f"{metrics['precision']:.3f}")
mc2.metric("Recall", f"{metrics['recall']:.3f}")
mc3.metric("F1 Score", f"{metrics['f1']:.3f}")
mc4.metric("PR-AUC", f"{metrics['pr_auc']:.3f}" if metrics.get("pr_auc") is not None else "N/A")

st.subheader("3. Batch CSV Upload Tester (Optional)")
uploaded = st.file_uploader("Upload a CSV with 'amount' and 'velocity' columns", type=["csv"])
if uploaded is not None:
    batch_df = pd.read_csv(uploaded)
    if {"amount", "velocity"}.issubset(batch_df.columns):
        batch_preds = predict_transactions(selected_model, batch_df[["amount", "velocity"]], threshold=threshold)
        result_df = pd.concat([batch_df.reset_index(drop=True), batch_preds.reset_index(drop=True)], axis=1)
        st.dataframe(result_df, use_container_width=True)
    else:
        st.warning("CSV must contain 'amount' and 'velocity' columns.")