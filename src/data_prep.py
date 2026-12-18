import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COL,
    TEST_SIZE,
)


def load_data(path=RAW_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download creditcard.csv from Kaggle and place it in data/raw/."
        )
    return pd.read_csv(path)


def run_eda(df: pd.DataFrame) -> None:
    print("=== Dataset Overview ===")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum():,}")

    class_counts = df[TARGET_COL].value_counts()
    fraud_pct = (class_counts[1] / len(df)) * 100
    print("\n=== Class Distribution ===")
    print(f"Legitimate (0): {class_counts[0]:,}")
    print(f"Fraud      (1): {class_counts[1]:,} ({fraud_pct:.4f}%)")

    print("\n=== Transaction Amount Summary by Class ===")
    print(df.groupby(TARGET_COL)["Amount"].describe().round(2))


def create_stratified_split(df: pd.DataFrame) -> None:
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    split_data = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }
    output_path = PROCESSED_DATA_DIR / "train_test_split.joblib"
    joblib.dump(split_data, output_path)

    print("\n=== Stratified Split Saved ===")
    print(f"Train set: {X_train.shape[0]:,} rows | Frauds: {y_train.sum()} ({y_train.mean()*100:.4f}%)")
    print(f"Test set : {X_test.shape[0]:,} rows | Frauds: {y_test.sum()} ({y_test.mean()*100:.4f}%)")
    print(f"Saved to : {output_path}")


if __name__ == "__main__":
    df = load_data()
    run_eda(df)
    create_stratified_split(df)
