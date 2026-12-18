import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import MODELS_DIR, PROCESSED_DATA_DIR


def load_model_bundle():
    return joblib.load(MODELS_DIR / "fraud_model.joblib")


def load_test_data():
    data = joblib.load(PROCESSED_DATA_DIR / "train_test_split.joblib")
    return data["X_test"], data["y_test"]


def create_explainer(pipeline):
    xgb_model = pipeline.named_steps["model"]
    return shap.TreeExplainer(xgb_model)


def get_transformed_features(pipeline, X: pd.DataFrame):
    prep = pipeline.named_steps["prep"]
    X_transformed = prep.transform(X)
    feature_names = list(prep.get_feature_names_out())
    return X_transformed, feature_names


def explain_transaction(pipeline, explainer, transaction_df: pd.DataFrame, top_n: int = 3) -> list[dict]:
    X_transformed, feature_names = get_transformed_features(pipeline, transaction_df)
    shap_values = explainer.shap_values(X_transformed)

    if isinstance(shap_values, list):
        row_shap = shap_values[1][0]
    else:
        row_shap = shap_values[0]

    impacts = [
        {"feature": name, "shap_value": round(float(val), 4)}
        for name, val in zip(feature_names, row_shap)
    ]
    impacts.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
    return impacts[:top_n]


def save_summary_plot(pipeline, explainer, X_sample: pd.DataFrame) -> None:
    X_transformed, feature_names = get_transformed_features(pipeline, X_sample)
    shap_values = explainer.shap_values(X_transformed)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_transformed, feature_names=feature_names, show=False)
    output_path = MODELS_DIR / "shap_summary.png"
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved global SHAP summary plot to: {output_path}")


def main():
    bundle = load_model_bundle()
    pipeline = bundle["pipeline"]
    threshold = bundle["threshold"]
    X_test, y_test = load_test_data()

    explainer = create_explainer(pipeline)

    sample_idx = y_test[y_test == 1].index[0]
    sample_tx = X_test.loc[[sample_idx]]
    prob = float(pipeline.predict_proba(sample_tx)[0, 1])
    top_factors = explain_transaction(pipeline, explainer, sample_tx, top_n=3)

    print("=== Sample Fraud Transaction Explanation ===")
    print(f"Fraud Probability : {prob:.4f} (Threshold: {threshold:.4f})")
    print("Top 3 Risk Factors:")
    for factor in top_factors:
        direction = "increases fraud risk" if factor["shap_value"] > 0 else "decreases fraud risk"
        print(f"  - {factor['feature']}: {factor['shap_value']:+.4f} ({direction})")

    save_summary_plot(pipeline, explainer, X_test.sample(n=1000, random_state=42))


if __name__ == "__main__":
    main()
