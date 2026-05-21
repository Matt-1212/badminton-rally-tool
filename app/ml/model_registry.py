"""
Classifier registry: maps classifier_type strings to scikit-learn or PyTorch models.

Supported types:
  mlp                — sklearn MLPClassifier (default)
  logistic_regression — sklearn LogisticRegression
  random_forest      — sklearn RandomForestClassifier
  xgboost            — xgboost.XGBClassifier (optional)
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def get_classifier(classifier_type: str, cfg: Any, n_features: Optional[int] = None):
    """
    Return an unfitted sklearn-compatible classifier.

    cfg: TrainingConfig
    """
    cw = cfg.class_weight if cfg.class_weight != "none" else None

    if classifier_type == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(
            hidden_layer_sizes=(256, 128),
            max_iter=cfg.max_epochs,
            learning_rate_init=cfg.learning_rate,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=cfg.early_stopping_patience,
            random_state=42,
            verbose=False,
        )

    if classifier_type == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(
            class_weight=cw,
            max_iter=1000,
            random_state=42,
        )

    if classifier_type == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=100,
            class_weight=cw,
            random_state=42,
            n_jobs=-1,
        )

    if classifier_type == "xgboost":
        try:
            from xgboost import XGBClassifier
            return XGBClassifier(
                n_estimators=100,
                learning_rate=cfg.learning_rate,
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=42,
            )
        except ImportError:
            logger.warning("xgboost not installed; falling back to random_forest")
            return get_classifier("random_forest", cfg, n_features)

    raise ValueError(
        f"Unknown classifier_type: {classifier_type!r}. "
        "Options: mlp, logistic_regression, random_forest, xgboost"
    )
