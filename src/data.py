from pathlib import Path
import pandas as pd

DATA_URL = (
    "https://raw.githubusercontent.com/blastchar/telco-customer-churn/"
    "master/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

TARGET = "Churn"
ID_COLUMN = "customerID"

def load_dataset(path: str = "data/raw/telco_churn.csv") -> pd.DataFrame:
    """Load local CSV, downloading the public sample dataset if absent."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if not file_path.exists():
        df = pd.read_csv(DATA_URL)
        df.to_csv(file_path, index=False)
    else:
        df = pd.read_csv(file_path)
    return df

def clean_types(df: pd.DataFrame) -> pd.DataFrame:
    """Make known numeric fields numeric; blank TotalCharges become NaN."""
    data = df.copy()
    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(
            data["TotalCharges"].astype(str).str.strip(),
            errors="coerce"
        )
    for col in ("tenure", "MonthlyCharges", "SeniorCitizen"):
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data

def validate_training_data(df: pd.DataFrame) -> None:
    if TARGET not in df.columns:
        raise ValueError(f"Training data must contain target column '{TARGET}'.")
    if df[TARGET].isna().any():
        raise ValueError("Target column contains missing values.")
    values = set(df[TARGET].astype(str).str.strip().unique())
    if not values.issubset({"Yes", "No"}):
        raise ValueError(f"Unexpected target values: {sorted(values)}")
    if len(values) != 2:
        raise ValueError("Training target must contain both Yes and No classes.")

def make_features_and_target(df: pd.DataFrame):
    data = clean_types(df)
    validate_training_data(data)
    y = data[TARGET].astype(str).str.strip().map({"No": 0, "Yes": 1})
    drop_cols = [c for c in (TARGET, ID_COLUMN) if c in data.columns]
    X = data.drop(columns=drop_cols)
    return X, y

def prepare_inference_data(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Align uploaded data to the model schema, rejecting missing predictors."""
    data = clean_types(df)
    data = data.drop(columns=[TARGET], errors="ignore")
    missing = [c for c in feature_columns if c not in data.columns]
    if missing:
        raise ValueError(
            "Your CSV is missing required columns: " + ", ".join(missing)
        )
    return data.loc[:, feature_columns].copy()
