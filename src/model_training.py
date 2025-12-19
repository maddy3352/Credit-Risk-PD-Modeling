"""Model training utilities for credit risk PD modelling.

This module provides functions to train and evaluate logistic regression and XGBoost
classifiers on data that have already been processed (e.g. WOE transformations).  The
functions return trained models, evaluation metrics and can optionally save visual
figures for the ROC curve and feature importance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import os


@dataclass
class ModelResults:
    model: Any
    auc: float
    gini: float


def train_logistic_regression(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.3, random_state: int = 42,
    save_roc_path: str | None = None
) -> ModelResults:
    """Train a logistic regression model and evaluate AUC/Gini.

    Parameters
    ----------
    X: pd.DataFrame
        Feature matrix (WOE-transformed or otherwise scaled).
    y: pd.Series
        Binary target variable.
    test_size: float
        Proportion of the dataset reserved for validation.
    random_state: int
        Random seed for reproducible train/test split.
    save_roc_path: str or None
        If provided, path to save the ROC curve plot.

    Returns
    -------
    ModelResults
        Contains the trained model and performance metrics.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    gini = 2 * auc - 1
    if save_roc_path:
        _plot_roc_curve(y_test, y_prob, auc, save_roc_path)
    return ModelResults(model=model, auc=auc, gini=gini)


def train_xgboost_classifier(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.3, random_state: int = 42,
    n_estimators: int = 200, max_depth: int = 3, learning_rate: float = 0.1,
    subsample: float = 0.8, colsample_bytree: float = 0.8,
    save_roc_path: str | None = None, save_feature_importance_path: str | None = None
) -> ModelResults:
    """Train an XGBoost classifier and evaluate AUC/Gini.

    Parameters
    ----------
    X: pd.DataFrame
        Feature matrix (WOE-transformed or otherwise scaled).
    y: pd.Series
        Binary target variable.
    test_size: float
        Proportion of the dataset reserved for validation.
    random_state: int
        Random seed for reproducible train/test split.
    n_estimators: int
        Number of boosting rounds.
    max_depth: int
        Maximum depth of each tree.
    learning_rate: float
        Learning rate (eta).
    subsample: float
        Subsample ratio for the training instances.
    colsample_bytree: float
        Subsample ratio for the columns.
    save_roc_path: str or None
        If provided, path to save the ROC curve plot.
    save_feature_importance_path: str or None
        If provided, path to save the feature importance bar chart.

    Returns
    -------
    ModelResults
        Contains the trained model and performance metrics.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        random_state=random_state,
        use_label_encoder=False,
    )
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    gini = 2 * auc - 1
    if save_roc_path:
        _plot_roc_curve(y_test, y_prob, auc, save_roc_path)
    if save_feature_importance_path:
        _plot_feature_importance(model, X.columns, save_feature_importance_path)
    return ModelResults(model=model, auc=auc, gini=gini)


def _plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, auc: float, save_path: str) -> None:
    """Plot and save the ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random model")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", linewidth=0.5)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def _plot_feature_importance(model: XGBClassifier, feature_names: pd.Index, save_path: str) -> None:
    """Plot and save feature importance from an XGBoost model."""
    importance = model.get_booster().get_score(importance_type="gain")
    # Map to full list of feature names with zero importance default
    importance_series = pd.Series({fn: importance.get(fn, 0.0) for fn in feature_names})
    importance_series = importance_series.sort_values(ascending=False)
    plt.figure(figsize=(8, 4))
    importance_series.plot(kind="bar")
    plt.title("XGBoost Feature Importance (Gain)")
    plt.ylabel("Importance")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()