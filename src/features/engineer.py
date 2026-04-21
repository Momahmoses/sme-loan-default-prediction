"""
Feature engineering for SME loan default prediction.
Generates domain-specific risk indicators from raw loan application data.
"""
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
import logging

logger = logging.getLogger(__name__)

HIGH_RISK_SECTORS = {"construction", "hospitality", "entertainment", "agriculture_subsistence"}
SECTOR_RISK_SCORES = {
    "fintech": 0.2, "ecommerce": 0.3, "agriculture_commercial": 0.3,
    "manufacturing": 0.35, "retail": 0.4, "services": 0.4,
    "healthcare": 0.45, "education": 0.45, "logistics": 0.5,
    "construction": 0.7, "hospitality": 0.65, "entertainment": 0.6,
    "agriculture_subsistence": 0.75, "unknown": 0.5,
}


class LoanFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.feature_names_ = []

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        if "loan_amount" in df.columns and "monthly_income" in df.columns:
            df["loan_to_income_ratio"] = np.where(
                df["monthly_income"] > 0,
                df["loan_amount"] / (df["monthly_income"] * 12),
                np.nan,
            )

        if "loan_amount" in df.columns and "business_assets" in df.columns:
            df["loan_to_asset_ratio"] = np.where(
                df["business_assets"] > 0,
                df["loan_amount"] / df["business_assets"],
                np.nan,
            )

        if "monthly_income" in df.columns and "monthly_expenses" in df.columns:
            df["debt_service_coverage"] = np.where(
                df["monthly_expenses"] > 0,
                df["monthly_income"] / df["monthly_expenses"],
                np.nan,
            )

        if "business_start_date" in df.columns:
            df["business_age_months"] = (
                (pd.Timestamp.now() - pd.to_datetime(df["business_start_date"], errors="coerce"))
                .dt.days / 30
            ).clip(0)

        if "sector" in df.columns:
            df["sector_risk_score"] = df["sector"].str.lower().map(SECTOR_RISK_SCORES).fillna(0.5)

        if "previous_default_count" in df.columns:
            df["has_prior_default"] = (df["previous_default_count"] > 0).astype(int)
            df["default_severity"] = np.where(
                df["previous_default_count"] == 0, 0,
                np.where(df["previous_default_count"] == 1, 1, 2)
            )

        if "mobile_money_months_active" in df.columns and "mobile_money_transaction_count" in df.columns:
            df["mobile_money_transaction_consistency"] = np.where(
                df["mobile_money_months_active"] > 0,
                df["mobile_money_transaction_count"] / df["mobile_money_months_active"],
                0,
            )

        if "loan_amount" in df.columns and "collateral_value" in df.columns:
            df["collateral_coverage_ratio"] = np.where(
                df["loan_amount"] > 0,
                df["collateral_value"] / df["loan_amount"],
                np.nan,
            )

        if "guarantor_count" in df.columns:
            df["has_guarantor"] = (df["guarantor_count"] > 0).astype(int)

        if "loan_purpose" in df.columns:
            productive_purposes = {"working_capital", "equipment", "expansion", "inventory"}
            df["is_productive_loan"] = df["loan_purpose"].str.lower().isin(productive_purposes).astype(int)

        if "num_employees" in df.columns:
            bins = [-1, 0, 4, 9, 49, 999]
            labels = ["sole_proprietor", "micro", "small", "medium", "large"]
            df["business_size"] = pd.cut(df["num_employees"], bins=bins, labels=labels)

        for col in ["loan_to_income_ratio", "loan_to_asset_ratio", "debt_service_coverage",
                    "collateral_coverage_ratio", "mobile_money_transaction_consistency"]:
            if col in df.columns:
                q99 = df[col].quantile(0.99)
                df[col] = df[col].clip(upper=q99)

        self.feature_names_ = df.columns.tolist()
        return df

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_
