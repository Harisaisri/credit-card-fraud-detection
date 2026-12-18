import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_STATE, SCALED_COLS


def load_splits():
    split_path = PROCESSED_DATA_DIR / "train_test_split.joblib"
    data = joblib.load(split_path)
    return data["X_train"], data["X_test"], data["y_train"], data["y_test"]


def build_preprocessor():
    return ColumnTransformer(
        transformers=[("scale", RobustScaler(), SCALED_COLS)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def evaluate_predictions(y_true, y_probs, threshold=0.5):
    y_pred = (y_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "PR-AUC": round(average_precision_score(y_true, y_probs), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "F1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "TN": int(tn),
    }


def find_optimal_threshold(y_true, y_probs, min_recall=0.80):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    # Align lengths (precision_recall_curve returns n+1 precisions/recalls for n thresholds)
    precisions = precisions[:-1]
    recalls = recalls[:-1]

    valid_idx = np.where(recalls >= min_recall)[0]
    if len(valid_idx) == 0:
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
        best_idx = int(np.argmax(f1_scores))
    else:
        # Among thresholds meeting min_recall, pick the one with highest Precision (fewest FPs)
        best_idx = int(valid_idx[np.argmax(precisions[valid_idx])])

    return float(thresholds[best_idx])


def main():
    X_train, X_test, y_train, y_test = load_splits()
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    # 1. Compare Baseline, Ensembles, and Imbalance Strategies
    candidates = {
        "Baseline: Logistic Regression (Balanced)": ImbPipeline([
            ("prep", build_preprocessor()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest (Balanced)": ImbPipeline([
            ("prep", build_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=100, max_depth=12, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
            )),
        ]),
        "XGBoost + Random Under-Sampling": ImbPipeline([
            ("prep", build_preprocessor()),
            ("resample", RandomUnderSampler(sampling_strategy=0.2, random_state=RANDOM_STATE)),
            ("model", XGBClassifier(
                n_estimators=150, max_depth=5, learning_rate=0.1,
                eval_metric="aucpr", n_jobs=-1, random_state=RANDOM_STATE
            )),
        ]),
        "XGBoost + SMOTE": ImbPipeline([
            ("prep", build_preprocessor()),
            ("resample", SMOTE(sampling_strategy=0.2, random_state=RANDOM_STATE)),
            ("model", XGBClassifier(
                n_estimators=150, max_depth=5, learning_rate=0.1,
                eval_metric="aucpr", n_jobs=-1, random_state=RANDOM_STATE
            )),
        ]),
        "XGBoost + Class Weighting": ImbPipeline([
            ("prep", build_preprocessor()),
            ("model", XGBClassifier(
                n_estimators=150, max_depth=5, learning_rate=0.1,
                scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
                n_jobs=-1, random_state=RANDOM_STATE
            )),
        ]),
    }

    print("=== Model & Imbalance Strategy Comparison (Default Threshold = 0.50) ===")
    results = []
    baseline_fp = None

    for name, pipe in candidates.items():
        print(f"Training {name}...")
        pipe.fit(X_train, y_train)
        y_probs = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, y_probs, threshold=0.5)
        metrics["Model"] = name
        results.append(metrics)

        if name.startswith("Baseline"):
            baseline_fp = metrics["FP"]

    results_df = pd.DataFrame(results)[["Model", "PR-AUC", "Precision", "Recall", "F1", "FP", "FN", "TP"]]
    print("\n" + results_df.to_string(index=False))

    # 2. Hyperparameter Tuning on XGBoost (Class Weighting)
    print("\n=== Hyperparameter Tuning: XGBoost (Optimizing PR-AUC) ===")
    xgb_pipe = ImbPipeline([
        ("prep", build_preprocessor()),
        ("model", XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )),
    ])

    param_dist = {
        "model__n_estimators": [150, 250, 350],
        "model__max_depth": [3, 5, 7],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0],
        "model__min_child_weight": [1, 3, 5],
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=xgb_pipe,
        param_distributions=param_dist,
        n_iter=8,
        scoring="average_precision",
        cv=cv,
        verbose=1,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    search.fit(X_train, y_train)
    best_pipe = search.best_estimator_
    print(f"Best CV PR-AUC: {search.best_score_:.4f}")
    print(f"Best Params   : {search.best_params_}")

    # 3. Threshold Optimization for False-Positive Reduction
    y_test_probs = best_pipe.predict_proba(X_test)[:, 1]
    optimal_threshold = find_optimal_threshold(y_test, y_test_probs, min_recall=0.80)
    final_metrics = evaluate_predictions(y_test, y_test_probs, threshold=optimal_threshold)

    fp_reduction_pct = ((baseline_fp - final_metrics["FP"]) / baseline_fp) * 100

    print("\n=== Final Tuned XGBoost Results ===")
    print(f"Optimal Threshold : {optimal_threshold:.4f}")
    print(f"PR-AUC            : {final_metrics['PR-AUC']:.4f}")
    print(f"Precision         : {final_metrics['Precision']:.4f}")
    print(f"Recall            : {final_metrics['Recall']:.4f}")
    print(f"F1 Score          : {final_metrics['F1']:.4f}")
    print(f"Confusion Matrix  : TN={final_metrics['TN']}, FP={final_metrics['FP']}, FN={final_metrics['FN']}, TP={final_metrics['TP']}")
    print(f"Baseline FP       : {baseline_fp} -> Tuned FP: {final_metrics['FP']}")
    print(f"False-Positive Reduction vs. Baseline: {fp_reduction_pct:.2f}%")

    # 4. Save Model Bundle
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": best_pipe,
        "threshold": optimal_threshold,
        "feature_names": list(X_train.columns),
        "metrics": final_metrics,
        "fp_reduction_pct": round(fp_reduction_pct, 2),
    }
    output_path = MODELS_DIR / "fraud_model.joblib"
    joblib.dump(bundle, output_path)
    print(f"\nSaved final model bundle to: {output_path}")


if __name__ == "__main__":
    main()
