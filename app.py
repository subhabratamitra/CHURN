from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

from src.data import prepare_inference_data
from src.recommendations import recommend_actions
from src.explainability import explain_customer

st.set_page_config(
    page_title="CustomerIQ | Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

ARTIFACT = Path("artifacts/customer_churn_pipeline.joblib")

@st.cache_resource
def load_bundle():
    if not ARTIFACT.exists():
        return None
    return joblib.load(ARTIFACT)

def risk_label(probability, low_cutoff, high_cutoff):
    if probability >= high_cutoff:
        return "High"
    if probability >= low_cutoff:
        return "Medium"
    return "Low"

st.title("CustomerIQ")
st.caption("Customer churn intelligence · Telecom model")
st.write(
    "Upload a customer CSV to estimate churn risk, inspect customer-level "
    "scores, and export a results file."
)

bundle = load_bundle()
if bundle is None:
    st.error("Trained model not found. Run `python train.py` first.")
    st.stop()

st.info(
    f"Loaded model: **{bundle['model_name']}**. "
    "This model is trained for the IBM Telco sample schema."
)

with st.sidebar:
    st.header("Prediction settings")
    low_cutoff = st.slider("Medium-risk threshold", 0.0, 1.0, 0.30, 0.05)
    high_cutoff = st.slider("High-risk threshold", 0.0, 1.0, 0.60, 0.05)
    if low_cutoff >= high_cutoff:
        st.warning("Medium threshold should be lower than high threshold.")
    st.caption("Thresholds are configurable screening bands, not calibrated business decisions.")

uploaded = st.file_uploader("Upload customer data (CSV)", type=["csv"])

if uploaded is not None:
    try:
        raw = pd.read_csv(uploaded)
        st.subheader("Uploaded data")
        st.write(f"{len(raw):,} rows · {len(raw.columns)} columns")
        with st.expander("Preview uploaded records"):
            st.dataframe(raw.head(10), use_container_width=True)

        feature_columns = bundle["feature_columns"]
        X = prepare_inference_data(raw, feature_columns)
        model = bundle["model"]

        probabilities = model.predict_proba(X)[:, 1]
        results = raw.copy()
        results["churn_probability"] = probabilities
        results["risk_level"] = [
            risk_label(p, low_cutoff, high_cutoff) for p in probabilities
        ]

        if "customerID" not in results.columns:
            results.insert(0, "customerID", [
                f"Uploaded-{i+1}" for i in range(len(results))
            ])

        if "MonthlyCharges" in results.columns:
            monthly = pd.to_numeric(results["MonthlyCharges"], errors="coerce").fillna(0)
            results["estimated_monthly_revenue_at_risk"] = (
                monthly * results["churn_probability"]
            )

        high_count = int((results["risk_level"] == "High").sum())
        medium_count = int((results["risk_level"] == "Medium").sum())
        low_count = int((results["risk_level"] == "Low").sum())
        expected_churn = float(results["churn_probability"].mean())

        st.subheader("Portfolio overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Customers analysed", f"{len(results):,}")
        c2.metric("Average churn probability", f"{expected_churn:.1%}")
        c3.metric("High-risk customers", f"{high_count:,}")
        c4.metric("Medium-risk customers", f"{medium_count:,}")

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            counts = results["risk_level"].value_counts().reindex(
                ["High", "Medium", "Low"], fill_value=0
            ).rename_axis("Risk").reset_index(name="Customers")
            fig = px.bar(counts, x="Risk", y="Customers", title="Customer risk segments")
            st.plotly_chart(fig, use_container_width=True)
        with chart_col2:
            fig = px.histogram(
                results, x="churn_probability", nbins=20,
                title="Predicted churn probability distribution"
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Customer predictions")
        sort_by = st.selectbox(
            "Sort customers by",
            ["churn_probability", "risk_level"]
        )
        st.dataframe(
            results.sort_values("churn_probability", ascending=False),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Customer explanation and suggested actions")
        selected_id = st.selectbox(
            "Select a customer",
            results["customerID"].astype(str).tolist()
        )
        selected_index = results.index[
            results["customerID"].astype(str) == selected_id
        ][0]
        selected_row = results.loc[selected_index]
        probability = float(selected_row["churn_probability"])

        st.metric("Estimated churn probability", f"{probability:.1%}")
        st.write(f"Risk segment: **{selected_row['risk_level']}**")

        actions = recommend_actions(selected_row)
        st.write("Potential retention actions:")
        for action in actions:
            st.write(f"- {action}")

        st.subheader("SHAP explanation")
        st.caption(
            "SHAP estimates how the model's input features contribute to this "
            "prediction relative to a background sample. Contributions explain "
            "the model, not real-world causation."
        )
        try:
            background = X.sample(
                n=min(100, len(X)), random_state=42
            )
            selected_features = X.loc[[selected_index]]
            shap_table, _ = explain_customer(
                model, selected_features, background
            )
            st.dataframe(
                shap_table.head(15),
                use_container_width=True,
                hide_index=True
            )
            top = shap_table.head(10).sort_values("shap_value")
            fig = px.bar(
                top, x="shap_value", y="feature", orientation="h",
                color="direction", title="Top SHAP contributions"
            )
            st.plotly_chart(fig, use_container_width=True)
        except Exception as shap_error:
            st.warning(
                "SHAP explanation could not be generated in this environment: "
                f"{shap_error}"
            )

        st.caption(
            "Retention suggestions below are transparent rule-based prompts, "
            "not causal prescriptions or automatically generated SHAP actions."
        )

        csv_bytes = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download prediction results (CSV)",
            data=csv_bytes,
            file_name="customeriq_churn_predictions.csv",
            mime="text/csv"
        )

        st.success("Prediction completed.")
    except Exception as exc:
        st.error(f"Could not process this CSV: {exc}")
        st.write(
            "Check that your CSV contains all required predictor columns "
            "from the IBM Telco training schema."
        )
else:
    st.subheader("Get started")
    st.write("Upload a CSV containing the telecom customer predictor columns.")
    st.write("You can use the sample dataset in `data/raw/` as a first test.")
