"""
Main training script: generate data → engineer features → train ensemble → evaluate → save.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import logging
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

from src.features.engineer import LoanFeatureEngineer
from src.models.trainer import LoanDefaultEnsemble, prepare_features
from src.evaluation.scorer import full_evaluation, business_impact, plot_roc_curve


def main():
    data_path = "data/raw/loan_applications.csv"
    if not os.path.exists(data_path):
        logger.info("Generating synthetic loan data...")
        from src.models.generate_data import generate_loan_data
        df = generate_loan_data(10000)
    else:
        df = pd.read_csv(data_path)

    logger.info(f"Loaded {len(df):,} loan records | Default rate: {df['default'].mean():.2%}")

    engineer = LoanFeatureEngineer()
    df_engineered = engineer.fit_transform(df)

    X, y = prepare_features(df_engineered)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    logger.info(f"Train: {len(X_train)} | Test: {len(X_test)}")

    model = LoanDefaultEnsemble()
    model.fit(X_train, y_train)

    probas = model.predict_proba(X_test)[:, 1]
    metrics = full_evaluation(y_test, probas)
    logger.info(f"\nTest Results:")
    for k, v in metrics.items():
        if k != "classification_report":
            logger.info(f"  {k}: {v}")

    impact = business_impact(y_test, probas)
    logger.info(f"\nBusiness Impact:")
    for k, v in impact.items():
        logger.info(f"  {k}: {v}")

    plot_roc_curve(y_test, probas)
    model.save("models/loan_default_ensemble.pkl")

    print("\n" + "=" * 50)
    print("TRAINING COMPLETE")
    print(f"  AUC-ROC:        {metrics['auc_roc']}")
    print(f"  Precision:      {metrics['precision']}")
    print(f"  Recall:         {metrics['recall']}")
    print(f"  Net Benefit:    {impact['net_benefit_NGN']}")
    print(f"  Loss Reduction: {impact['loss_reduction_pct']}%")
    print("=" * 50)


if __name__ == "__main__":
    main()
