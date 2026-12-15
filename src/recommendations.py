import pandas as pd

def recommend_actions(row: pd.Series) -> list[str]:
    """Simple transparent rule-based suggestions; not causal prescriptions."""
    actions = []
    contract = str(row.get("Contract", "")).lower()
    tenure = pd.to_numeric(row.get("tenure", 0), errors="coerce")
    monthly = pd.to_numeric(row.get("MonthlyCharges", 0), errors="coerce")

    if "month-to-month" in contract:
        actions.append("Consider explaining the benefits of longer-term plans.")
    if pd.notna(tenure) and tenure < 12:
        actions.append("Consider an onboarding check-in for this newer customer.")
    if pd.notna(monthly) and monthly >= 80:
        actions.append("Review plan fit and whether the customer understands the charges.")
    if str(row.get("TechSupport", "")).lower() == "no":
        actions.append("Offer information about available technical support.")
    if str(row.get("OnlineSecurity", "")).lower() == "no":
        actions.append("Explain available online security options if relevant.")
    if not actions:
        actions.append("Consider a routine satisfaction check-in.")
    return actions
