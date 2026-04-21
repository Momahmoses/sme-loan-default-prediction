"""
Generates synthetic SME loan application data with realistic default patterns.
23% default rate — matching the problem statement.
"""
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

np.random.seed(42)

SECTORS = [
    "fintech", "ecommerce", "retail", "manufacturing", "services",
    "healthcare", "education", "logistics", "construction",
    "hospitality", "agriculture_commercial", "agriculture_subsistence",
]

SECTOR_DEFAULT_RATE = {
    "fintech": 0.08, "ecommerce": 0.12, "retail": 0.18, "manufacturing": 0.15,
    "services": 0.16, "healthcare": 0.11, "education": 0.10, "logistics": 0.20,
    "construction": 0.35, "hospitality": 0.30, "agriculture_commercial": 0.18,
    "agriculture_subsistence": 0.45,
}

LOAN_PURPOSES = [
    "working_capital", "equipment", "expansion", "inventory",
    "debt_refinancing", "personal_use", "unknown",
]


def generate_loan_data(n: int = 10000) -> pd.DataFrame:
    records = []
    for i in range(n):
        sector = np.random.choice(SECTORS)
        monthly_income = np.random.lognormal(13, 0.8)
        loan_amount = monthly_income * np.random.uniform(2, 24)
        business_age_months = np.random.exponential(36)
        previous_defaults = np.random.choice([0, 0, 0, 1, 2], p=[0.70, 0.15, 0.05, 0.07, 0.03])
        credit_score = np.random.normal(600, 100).clip(300, 850)
        collateral_value = loan_amount * np.random.uniform(0, 2.5)
        num_employees = max(0, int(np.random.exponential(5)))
        mobile_months = np.random.randint(0, 60)
        mobile_transactions = mobile_months * np.random.poisson(8) if mobile_months > 0 else 0
        purpose = np.random.choice(LOAN_PURPOSES, p=[0.30, 0.20, 0.15, 0.15, 0.08, 0.07, 0.05])
        guarantors = np.random.choice([0, 1, 2], p=[0.4, 0.45, 0.15])

        base_default_prob = SECTOR_DEFAULT_RATE[sector]
        if previous_defaults > 0:
            base_default_prob *= 1.5 + previous_defaults * 0.3
        if loan_amount / (monthly_income * 12) > 1.0:
            base_default_prob *= 1.3
        if credit_score < 500:
            base_default_prob *= 1.4
        elif credit_score > 700:
            base_default_prob *= 0.7
        if business_age_months < 12:
            base_default_prob *= 1.25
        if guarantors > 0:
            base_default_prob *= 0.85
        if collateral_value > loan_amount:
            base_default_prob *= 0.8
        if purpose in {"debt_refinancing", "personal_use"}:
            base_default_prob *= 1.2

        default = int(np.random.random() < min(0.95, base_default_prob))

        start_date = datetime.now() - timedelta(days=int(business_age_months * 30))
        records.append({
            "loan_id": f"LOAN-{i:06d}",
            "sector": sector,
            "loan_amount": round(loan_amount),
            "monthly_income": round(monthly_income),
            "monthly_expenses": round(monthly_income * np.random.uniform(0.4, 0.95)),
            "business_assets": round(loan_amount * np.random.uniform(0.5, 3.0)),
            "business_start_date": start_date.strftime("%Y-%m-%d"),
            "previous_default_count": previous_defaults,
            "credit_score": round(credit_score),
            "collateral_value": round(collateral_value),
            "num_employees": num_employees,
            "mobile_money_months_active": mobile_months,
            "mobile_money_transaction_count": mobile_transactions,
            "loan_purpose": purpose,
            "guarantor_count": guarantors,
            "loan_term_months": np.random.choice([6, 12, 18, 24, 36]),
            "interest_rate": round(np.random.uniform(8, 25), 1),
            "default": default,
        })

    df = pd.DataFrame(records)
    os.makedirs("data/raw", exist_ok=True)
    df.to_csv("data/raw/loan_applications.csv", index=False)
    print(f"Generated {n:,} loan records | Default rate: {df['default'].mean():.2%}")
    return df


if __name__ == "__main__":
    df = generate_loan_data(10000)
    print("\nDefault rate by sector:")
    print(df.groupby("sector")["default"].mean().sort_values(ascending=False).map("{:.1%}".format).to_string())
