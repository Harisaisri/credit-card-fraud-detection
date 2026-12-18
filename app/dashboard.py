import json
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
SINGLE_API_URL = f"{API_BASE_URL}/predict"
BATCH_API_URL = f"{API_BASE_URL}/predict_batch"

REQUIRED_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
DEFAULT_THRESHOLD = 0.9318

SAMPLE_LEGIT = {f"V{i}": 0.0 for i in range(1, 29)}
SAMPLE_LEGIT.update({"Time": 1000.0, "Amount": 49.99})

SAMPLE_FRAUD = {
    "Time": 406.0, "V1": -2.3122, "V2": 1.9520, "V3": -1.6099, "V4": 3.9979,
    "V5": -0.5222, "V6": -1.4265, "V7": -2.5374, "V8": 1.3917, "V9": -2.7701,
    "V10": -2.7723, "V11": 3.2020, "V12": -2.8999, "V13": -0.5952, "V14": -4.2893,
    "V15": 0.3897, "V16": -1.1407, "V17": -2.8301, "V18": -0.0168, "V19": 0.4170,
    "V20": 0.1269, "V21": 0.5172, "V22": -0.0350, "V23": -0.4652, "V24": 0.3202,
    "V25": 0.0445, "V26": 0.1778, "V27": 0.2611, "V28": -0.1433, "Amount": 0.0,
}


def determine_decision(probability: float, threshold: float) -> str:
    """Map fraud probability to APPROVE, REVIEW, or BLOCK using the active threshold."""
    if probability >= threshold:
        return "BLOCK"
    if probability >= threshold * 0.5:
        return "REVIEW"
    return "APPROVE"


def estimate_transaction_cost(
    decision: str,
    probability: float,
    amount: float,
    review_cost: float,
    false_decline_cost: float,
) -> float:
    """Estimate expected financial cost of a single transaction decision."""
    if decision == "APPROVE":
        return probability * amount
    if decision == "REVIEW":
        return review_cost
    return (1.0 - probability) * false_decline_cost


def describe_shap_impact(feature: str, shap_value: float) -> str:
    """Translate a numerical SHAP value into a plain-English risk statement."""
    magnitude = abs(shap_value)
    if magnitude >= 2.0:
        strength = "strongly"
    elif magnitude >= 0.5:
        strength = "moderately"
    else:
        strength = "slightly"

    direction = "increased" if shap_value > 0 else "decreased"
    return f"**{feature}** {strength} {direction} fraud risk ({shap_value:+.4f})"


def build_shap_chart(factors_df: pd.DataFrame) -> alt.Chart:
    """Create a color-coded horizontal bar chart for SHAP risk factors."""
    chart_df = factors_df.copy()
    chart_df["impact"] = chart_df["shap_value"].apply(
        lambda val: "Increases Risk" if val > 0 else "Decreases Risk"
    )

    return (
        alt.Chart(chart_df)
        .mark_bar(cornerRadius=4)
        .encode(
            x=alt.X("shap_value:Q", title="SHAP Value (Impact on Fraud Risk)"),
            y=alt.Y("feature:N", sort="-x", title="Feature"),
            color=alt.Color(
                "impact:N",
                scale=alt.Scale(
                    domain=["Increases Risk", "Decreases Risk"],
                    range=["#e74c3c", "#2ecc71"],
                ),
                legend=alt.Legend(title="Risk Direction"),
            ),
            tooltip=["feature", "shap_value", "impact"],
        )
        .properties(height=220)
    )


def build_sample_batch_csv() -> bytes:
    """Generate a small sample CSV with both legitimate and fraudulent rows."""
    sample_df = pd.DataFrame([SAMPLE_LEGIT, SAMPLE_FRAUD, SAMPLE_LEGIT])[REQUIRED_COLUMNS]
    return sample_df.to_csv(index=False).encode("utf-8")


def render_sidebar_controls() -> tuple[float, float, float]:
    """Render sidebar controls for threshold and business cost simulation."""
    st.sidebar.header("Threshold & Cost Simulator")
    active_threshold = st.sidebar.slider(
        "Block Threshold",
        min_value=0.10,
        max_value=0.99,
        value=DEFAULT_THRESHOLD,
        step=0.01,
        help="Model optimal threshold is 0.9318. REVIEW triggers at half of this value.",
    )
    st.sidebar.caption(f"Review Cutoff: {active_threshold * 0.5:.4f}")

    review_cost = st.sidebar.number_input(
        "Manual Review Cost ($)",
        min_value=0.0,
        value=5.0,
        step=1.0,
    )
    false_decline_cost = st.sidebar.number_input(
        "False Decline Cost ($)",
        min_value=0.0,
        value=25.0,
        step=5.0,
    )
    return active_threshold, review_cost, false_decline_cost


def render_single_transaction_tab(
    active_threshold: float,
    review_cost: float,
    false_decline_cost: float,
) -> None:
    """Render the single-transaction scoring and SHAP explainability view."""
    if "payload" not in st.session_state:
        st.session_state.payload = SAMPLE_LEGIT.copy()

    col_btn1, col_btn2, _ = st.columns([1, 1, 3])
    with col_btn1:
        if st.button("Load Sample Legitimate"):
            st.session_state.payload = SAMPLE_LEGIT.copy()
    with col_btn2:
        if st.button("Load Sample Fraud"):
            st.session_state.payload = SAMPLE_FRAUD.copy()

    st.divider()
    left_col, right_col = st.columns([1, 1])

    with left_col:
        st.subheader("Transaction Input")
        st.session_state.payload["Amount"] = st.number_input(
            "Amount ($)",
            min_value=0.0,
            value=float(st.session_state.payload["Amount"]),
            step=10.0,
        )
        st.session_state.payload["Time"] = st.number_input(
            "Time (seconds)",
            min_value=0.0,
            value=float(st.session_state.payload["Time"]),
            step=100.0,
        )

        with st.expander("Edit Key PCA Features (V14, V10, V7, V4)"):
            for feat in ["V14", "V10", "V7", "V4"]:
                st.session_state.payload[feat] = st.number_input(
                    feat,
                    value=float(st.session_state.payload[feat]),
                    format="%.4f",
                )

        with st.expander("View / Edit Full JSON Payload"):
            raw_json = st.text_area(
                "JSON",
                value=json.dumps(st.session_state.payload, indent=2),
                height=250,
            )
            try:
                st.session_state.payload = json.loads(raw_json)
            except json.JSONDecodeError:
                st.error("Invalid JSON format.")

        predict_clicked = st.button(
            "Analyze Transaction",
            type="primary",
            use_container_width=True,
        )

    with right_col:
        st.subheader("Risk Assessment")
        if predict_clicked:
            try:
                response = requests.post(
                    SINGLE_API_URL,
                    json=st.session_state.payload,
                    timeout=10,
                )
                response.raise_for_status()
                result = response.json()

                prob = result["fraud_probability"]
                decision = determine_decision(prob, active_threshold)
                est_cost = estimate_transaction_cost(
                    decision,
                    prob,
                    float(st.session_state.payload["Amount"]),
                    review_cost,
                    false_decline_cost,
                )

                if decision == "BLOCK":
                    st.error(f"### Decision: {decision}")
                elif decision == "REVIEW":
                    st.warning(f"### Decision: {decision}")
                else:
                    st.success(f"### Decision: {decision}")

                m1, m2, m3 = st.columns(3)
                m1.metric("Fraud Probability", f"{prob * 100:.2f}%")
                m2.metric("Active Threshold", f"{active_threshold * 100:.2f}%")
                m3.metric("Est. Expected Cost", f"${est_cost:.2f}")
                st.progress(min(max(prob, 0.0), 1.0))

                st.markdown("**Top 3 SHAP Risk Factors**")
                factors_df = pd.DataFrame(result["top_risk_factors"])
                st.altair_chart(build_shap_chart(factors_df), use_container_width=True)

                for _, row in factors_df.iterrows():
                    st.markdown(f"- {describe_shap_impact(row['feature'], row['shap_value'])}")

            except requests.exceptions.ConnectionError:
                st.error("Could not connect to FastAPI. Make sure `uvicorn api.main:app --reload` is running.")
            except Exception as err:
                st.error(f"Request failed: {err}")
        else:
            st.info("Click **Analyze Transaction** to score the current payload.")


def render_batch_upload_tab(
    active_threshold: float,
    review_cost: float,
    false_decline_cost: float,
) -> None:
    """Render the CSV batch upload, simulated threshold summary, and flagged export view."""
    st.subheader("Batch Transaction Screening")
    st.write("Upload a CSV containing `Time`, `V1`–`V28`, and `Amount` to score multiple transactions at once.")

    st.download_button(
        label="Download Sample Batch CSV",
        data=build_sample_batch_csv(),
        file_name="sample_transactions.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Transactions CSV", type=["csv"])
    if uploaded_file is None:
        return

    df = pd.read_csv(uploaded_file)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        st.error(f"Missing required columns: {', '.join(missing_cols)}")
        return

    st.write(f"Loaded **{len(df)}** transactions.")
    if not st.button("Run Batch Analysis", type="primary"):
        return

    payload = df[REQUIRED_COLUMNS].to_dict(orient="records")
    try:
        response = requests.post(BATCH_API_URL, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()

        preds_df = pd.DataFrame(result["predictions"])
        results_df = df.copy()
        results_df["fraud_probability"] = preds_df["fraud_probability"]
        results_df["decision"] = results_df["fraud_probability"].apply(
            lambda prob: determine_decision(prob, active_threshold)
        )
        results_df["est_cost"] = results_df.apply(
            lambda row: round(
                estimate_transaction_cost(
                    row["decision"],
                    row["fraud_probability"],
                    float(row["Amount"]),
                    review_cost,
                    false_decline_cost,
                ),
                2,
            ),
            axis=1,
        )

        approved_count = int((results_df["decision"] == "APPROVE").sum())
        review_count = int((results_df["decision"] == "REVIEW").sum())
        blocked_count = int((results_df["decision"] == "BLOCK").sum())
        total_est_cost = float(results_df["est_cost"].sum())

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Scored", len(results_df))
        c2.metric("Approved", approved_count)
        c3.metric("Review", review_count)
        c4.metric("Blocked", blocked_count)
        c5.metric("Est. Total Cost", f"${total_est_cost:.2f}")

        flagged_df = results_df[results_df["decision"].isin(["REVIEW", "BLOCK"])]

        st.markdown("**All Scored Transactions**")
        st.dataframe(
            results_df[["Time", "Amount", "fraud_probability", "decision", "est_cost"]],
            use_container_width=True,
        )

        st.markdown(f"**Flagged Transactions ({len(flagged_df)})**")
        if flagged_df.empty:
            st.success("No transactions were flagged for REVIEW or BLOCK.")
        else:
            st.dataframe(
                flagged_df[["Time", "Amount", "fraud_probability", "decision", "est_cost"]],
                use_container_width=True,
            )
            st.download_button(
                label="Download Flagged Transactions (CSV)",
                data=flagged_df.to_csv(index=False).encode("utf-8"),
                file_name="flagged_transactions.csv",
                mime="text/csv",
            )

    except requests.exceptions.ConnectionError:
        st.error("Could not connect to FastAPI. Make sure `uvicorn api.main:app --reload` is running.")
    except Exception as err:
        st.error(f"Batch request failed: {err}")


st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="🛡️", layout="wide")
st.title("🛡️ Credit Card Fraud Detection Dashboard")
st.caption("Real-time and batch transaction risk scoring powered by XGBoost, SHAP, and FastAPI")

active_threshold, review_cost, false_decline_cost = render_sidebar_controls()
tab_single, tab_batch = st.tabs(["Single Transaction", "Batch CSV Upload"])

with tab_single:
    render_single_transaction_tab(active_threshold, review_cost, false_decline_cost)

with tab_batch:
    render_batch_upload_tab(active_threshold, review_cost, false_decline_cost)
