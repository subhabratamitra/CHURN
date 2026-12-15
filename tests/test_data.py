import pandas as pd
from src.data import clean_types, make_features_and_target

def test_total_charges_conversion():
    frame = pd.DataFrame({
        "customerID": ["a", "b"],
        "TotalCharges": [" ", "120.50"],
        "tenure": ["1", "2"],
        "Churn": ["No", "Yes"]
    })
    cleaned = clean_types(frame)
    assert pd.isna(cleaned.loc[0, "TotalCharges"])
    assert cleaned.loc[1, "TotalCharges"] == 120.50

def test_target_encoding_and_id_removal():
    frame = pd.DataFrame({
        "customerID": ["a", "b"],
        "tenure": [2, 10],
        "Churn": ["No", "Yes"]
    })
    X, y = make_features_and_target(frame)
    assert "customerID" not in X.columns
    assert y.tolist() == [0, 1]
