import numpy as np
import pandas as pd
import shap

def explain_customer(pipeline, row: pd.DataFrame, background: pd.DataFrame):
    """
    Generate SHAP values for the positive (Churn=Yes) class.
    The input rows must already match the model's raw feature schema.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]

    background_transformed = preprocessor.transform(background)
    row_transformed = preprocessor.transform(row)

    # Limit background size to keep interactive explanations responsive.
    if hasattr(background_transformed, "shape") and background_transformed.shape[0] > 100:
        background_transformed = background_transformed[:100]

    explainer = shap.Explainer(estimator, background_transformed)
    explanation = explainer(row_transformed)

    values = explanation.values
    base_values = explanation.base_values

    # SHAP may return (rows, features, classes) for classifiers.
    if len(values.shape) == 3:
        values = values[:, :, 1]
    values = np.asarray(values).reshape(-1)

    feature_names = preprocessor.get_feature_names_out()
    result = pd.DataFrame({
        "feature": feature_names,
        "shap_value": values
    })
    result["direction"] = np.where(
        result["shap_value"] >= 0,
        "Pushes toward churn",
        "Pushes away from churn"
    )
    result["absolute_impact"] = result["shap_value"].abs()
    return result.sort_values("absolute_impact", ascending=False), base_values
