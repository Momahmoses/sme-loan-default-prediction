"""
Train XGBoost + LightGBM ensemble with SMOTE for class imbalance.
Includes cross-validation, Optuna hyperparameter tuning, and SHAP explainability.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import joblib
import logging
import os
import warnings
warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

try:
    import xgboost as xgb
    import lightgbm as lgb
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    ML_DEPS = True
except ImportError:
    ML_DEPS = False
    logger.warning("xgboost/lightgbm/imbalanced-learn not installed — using LogisticRegression fallback")

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA = True
except ImportError:
    OPTUNA = False

try:
    import shap
    SHAP = True
except ImportError:
    SHAP = False


NUMERIC_FEATURES = [
    "loan_amount", "monthly_income", "business_age_months", "loan_to_income_ratio",
    "loan_to_asset_ratio", "debt_service_coverage", "sector_risk_score",
    "previous_default_count", "mobile_money_transaction_consistency",
    "collateral_coverage_ratio", "credit_score", "num_employees",
    "has_prior_default", "has_guarantor", "is_productive_loan",
]


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    available = [c for c in NUMERIC_FEATURES if c in df.columns]
    X = df[available].copy()

    for col in X.select_dtypes(include=["object", "category"]).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    X = X.fillna(X.median())
    y = df["default"].astype(int) if "default" in df.columns else pd.Series(np.zeros(len(df), dtype=int))
    return X, y


def tune_xgboost(X_train, y_train, n_trials=30) -> dict:
    if not OPTUNA:
        return {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 300,
                "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3}

    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "scale_pos_weight": y_train.value_counts()[0] / y_train.value_counts()[1],
            "eval_metric": "auc",
            "use_label_encoder": False,
            "random_state": 42,
        }
        model = xgb.XGBClassifier(**params)
        scores = cross_val_score(model, X_train, y_train, cv=3, scoring="roc_auc", n_jobs=-1)
        return scores.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    logger.info(f"Best XGBoost AUC (CV): {study.best_value:.4f}")
    return study.best_params


class LoanDefaultEnsemble:
    def __init__(self):
        self.xgb_model = None
        self.lgb_model = None
        self.meta_learner = None
        self.feature_names = []

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.feature_names = X.columns.tolist()
        logger.info(f"Training ensemble on {len(X)} samples | Default rate: {y.mean():.2%}")

        if ML_DEPS:
            smote = SMOTE(random_state=42, k_neighbors=5)
            X_res, y_res = smote.fit_resample(X, y)
            logger.info(f"After SMOTE: {len(X_res)} samples | Balance: {y_res.mean():.2%}")

            best_xgb_params = tune_xgboost(X_res, y_res, n_trials=20)
            self.xgb_model = xgb.XGBClassifier(
                **best_xgb_params,
                eval_metric="auc",
                use_label_encoder=False,
                random_state=42,
            )
            self.lgb_model = lgb.LGBMClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=6,
                num_leaves=63, subsample=0.8, colsample_bytree=0.8,
                class_weight="balanced", random_state=42, verbose=-1,
            )

            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            xgb_oof = np.zeros(len(X_res))
            lgb_oof = np.zeros(len(X_res))

            for fold, (train_idx, val_idx) in enumerate(cv.split(X_res, y_res)):
                X_tr, X_val = X_res.iloc[train_idx], X_res.iloc[val_idx]
                y_tr, y_val = y_res.iloc[train_idx], y_res.iloc[val_idx]
                self.xgb_model.fit(X_tr, y_tr)
                self.lgb_model.fit(X_tr, y_tr)
                xgb_oof[val_idx] = self.xgb_model.predict_proba(X_val)[:, 1]
                lgb_oof[val_idx] = self.lgb_model.predict_proba(X_val)[:, 1]
                fold_auc = roc_auc_score(y_val, (xgb_oof[val_idx] + lgb_oof[val_idx]) / 2)
                logger.info(f"Fold {fold+1} AUC: {fold_auc:.4f}")

            stack_features = np.column_stack([xgb_oof, lgb_oof])
            self.meta_learner = LogisticRegression(random_state=42)
            self.meta_learner.fit(stack_features, y_res)

            self.xgb_model.fit(X_res, y_res)
            self.lgb_model.fit(X_res, y_res)
        else:
            self.meta_learner = LogisticRegression(class_weight="balanced", random_state=42)
            self.meta_learner.fit(X, y)

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if ML_DEPS and self.xgb_model and self.lgb_model:
            xgb_proba = self.xgb_model.predict_proba(X)[:, 1]
            lgb_proba = self.lgb_model.predict_proba(X)[:, 1]
            stack = np.column_stack([xgb_proba, lgb_proba])
            return self.meta_learner.predict_proba(stack)
        else:
            return self.meta_learner.predict_proba(X)

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)

    def score(self, X: pd.DataFrame, y: pd.Series) -> dict:
        proba = self.predict_proba(X)[:, 1]
        preds = self.predict(X)
        return {
            "auc_roc": round(roc_auc_score(y, proba), 4),
            "classification_report": classification_report(y, preds),
        }

    def explain(self, X: pd.DataFrame, max_display: int = 15):
        if not SHAP or not ML_DEPS:
            logger.warning("SHAP not available")
            return None
        explainer = shap.TreeExplainer(self.xgb_model)
        shap_values = explainer.shap_values(X)
        return {"shap_values": shap_values, "expected_value": explainer.expected_value}

    def save(self, path: str = "models/loan_default_ensemble.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Model saved → {path}")

    @classmethod
    def load(cls, path: str = "models/loan_default_ensemble.pkl"):
        return joblib.load(path)
