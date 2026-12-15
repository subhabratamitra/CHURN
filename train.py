import json
from src.data import load_dataset, make_features_and_target
from src.modeling import train_and_save

def main():
    print("CustomerIQ — model training")
    df = load_dataset()
    print(f"Loaded {len(df):,} rows and {len(df.columns)} columns.")
    X, y = make_features_and_target(df)
    print(f"Training features: {X.shape[1]}")
    print(f"Churn rate: {y.mean():.2%}")

    name, metrics, comparison = train_and_save(X, y)
    print("\nModel comparison:")
    print(comparison.to_string(index=False))
    print(f"\nSelected model: {name}")
    print("Holdout metrics:")
    print(json.dumps(metrics, indent=2))
    print("\nSaved model to artifacts/customer_churn_pipeline.joblib")
    print("Saved reports to reports/")

if __name__ == "__main__":
    main()
