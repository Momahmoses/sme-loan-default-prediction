"""
SHAP-based model explainability. Explains individual loan decisions to loan officers.
"""
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

FEATURE_EXPLANATIONS = {
    "loan_to_income_ratio": "Loan size relative to annual income",
    "sector_risk_score": "Historical default rate for this business sector",
    "previous_default_count": "Number of prior loan defaults",
    "business_age_months": "Age of the business in months",
    "mobile_money_transaction_consistency": "Regularity of mobile money activity",
    "credit_score": "Credit bureau score",
    "collateral_coverage_ratio": "Collateral value as a fraction of loan amount",
    "debt_service_coverage": "Income-to-expense ratio",
    "has_prior_default": "Whether any prior default exists",
    "has_guarantor": "Whether a guarantor is present",
}


def explain_decision(features: pd.Series, shap_values: np.ndarray,
                     risk_score: float, threshold: float = 0.5) -> dict:
    decision = "DECLINE" if risk_score >= threshold else "APPROVE"
    top_risk_factors = []
    top_protective_factors = []

    if shap_values is not None:
        feature_names = features.index.tolist()
        for i, shap_val in enumerate(shap_values):
            if i >= len(feature_names):
                break
            fname = feature_names[i]
            description = FEATURE_EXPLANATIONS.get(fname, fname.replace("_", " ").title())
            fvalue = features.iloc[i]
            entry = {
                "feature": fname,
                "description": description,
                "value": round(float(fvalue), 3) if pd.notna(fvalue) else "N/A",
                "impact": round(float(shap_val), 4),
            }
            if shap_val > 0.02:
                top_risk_factors.append(entry)
            elif shap_val < -0.02:
                top_protective_factors.append(entry)

    top_risk_factors = sorted(top_risk_factors, key=lambda x: x["impact"], reverse=True)[:5]
    top_protective_factors = sorted(top_protective_factors, key=lambda x: x["impact"])[:3]

    return {
        "decision": decision,
        "risk_score": round(risk_score * 100, 1),
        "risk_level": "HIGH" if risk_score >= 0.7 else "MEDIUM" if risk_score >= 0.4 else "LOW",
        "top_risk_factors": top_risk_factors,
        "top_protective_factors": top_protective_factors,
        "recommendation": _generate_recommendation(decision, top_risk_factors, top_protective_factors),
    }


def _generate_recommendation(decision: str, risk_factors: list, protective_factors: list) -> str:
    if decision == "APPROVE":
        return "Loan approved. Standard monitoring recommended."

    if not risk_factors:
        return "Review manually — borderline case."

    top = risk_factors[0]["description"] if risk_factors else "multiple risk factors"
    recs = [f"Primary concern: {top}."]
    if any("default" in f["feature"] for f in risk_factors):
        recs.append("Request explanation for previous default(s).")
    if any("sector" in f["feature"] for f in risk_factors):
        recs.append("Consider sector-specific collateral requirements.")
    if any("income" in f["feature"] for f in risk_factors):
        recs.append("Request 6 months of bank statements to verify income.")
    recs.append("Consider requiring additional guarantor or collateral.")
    return " ".join(recs)


def batch_explain(df: pd.DataFrame, model, feature_cols: list) -> pd.DataFrame:
    try:
        import shap
        X = df[feature_cols].fillna(df[feature_cols].median())
        probas = model.predict_proba(X)[:, 1]
        explainer = shap.TreeExplainer(model.xgb_model)
        shap_values = explainer.shap_values(X)
        results = []
        for i, (_, row) in enumerate(X.iterrows()):
            explanation = explain_decision(row, shap_values[i], probas[i])
            results.append({
                "loan_id": df.iloc[i].get("loan_id", i),
                "risk_score": explanation["risk_score"],
                "decision": explanation["decision"],
                "risk_level": explanation["risk_level"],
                "top_risk_factor": explanation["top_risk_factors"][0]["description"] if explanation["top_risk_factors"] else "N/A",
                "recommendation": explanation["recommendation"],
            })
        return pd.DataFrame(results)
    except Exception as e:
        logger.warning(f"SHAP explanation failed: {e}. Returning score-only results.")
        X = df[feature_cols].fillna(df[feature_cols].median())
        probas = model.predict_proba(X)[:, 1]
        return pd.DataFrame({
            "loan_id": df.get("loan_id", range(len(df))),
            "risk_score": (probas * 100).round(1),
            "decision": ["DECLINE" if p >= 0.5 else "APPROVE" for p in probas],
        })
