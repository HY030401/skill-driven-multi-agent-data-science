"""Leakage-safe sklearn pipelines, cross-validation, and one-shot final evaluation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from validation import REQUIRED_METRICS, ValidationError


CV_SEED = 42
CV_FOLDS = 5
SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "balanced_accuracy": "balanced_accuracy",
}


def build_preprocessor(
    X: pd.DataFrame, *, scale_numeric: bool
) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = [
        column for column in X.columns if column not in numeric_features
    ]
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_features:
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_pipelines(X_train: pd.DataFrame) -> dict[str, Pipeline]:
    return {
        "dummy_baseline": Pipeline(
            [("model", DummyClassifier(strategy="most_frequent"))]
        ),
        "logistic_regression": Pipeline(
            [
                ("preprocess", build_preprocessor(X_train, scale_numeric=True)),
                ("model", LogisticRegression(max_iter=1000, random_state=CV_SEED)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("preprocess", build_preprocessor(X_train, scale_numeric=False)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=5,
                        random_state=CV_SEED,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }


def cross_validate_models(
    pipelines: Mapping[str, Pipeline], X_train: pd.DataFrame, y_train: pd.Series
) -> dict[str, dict[str, float]]:
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)
    results: dict[str, dict[str, float]] = {}
    for model_name, pipeline in pipelines.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=folds,
            scoring=SCORING,
            n_jobs=1,
            error_score="raise",
            return_train_score=False,
        )
        results[model_name] = {
            f"{metric}_mean": float(np.mean(scores[f"test_{metric}"]))
            for metric in REQUIRED_METRICS
        }
        results[model_name].update(
            {
                f"{metric}_std": float(np.std(scores[f"test_{metric}"], ddof=0))
                for metric in REQUIRED_METRICS
            }
        )
    return results


def metric_values(y_true: Sequence[int], predictions: Sequence[int], scores: Sequence[float]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
    }


def _positive_scores(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))[:, 1]
    decision = np.asarray(model.decision_function(X))
    return decision


class FinalHoldoutEvaluator:
    """Evaluate an approved experiment once; this evaluator is never an agent tool."""

    def __init__(self) -> None:
        self._evaluated_experiments: set[str] = set()

    def evaluate(
        self,
        *,
        experiment_id: str,
        selected_pipeline: Pipeline,
        baseline_pipeline: Pipeline,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_holdout: pd.DataFrame,
        y_holdout: pd.Series,
        approved: bool,
        critic_is_genuine: bool,
    ) -> dict[str, Any]:
        if experiment_id in self._evaluated_experiments:
            raise ValidationError(
                f"Final hold-out evaluation was already attempted for {experiment_id}."
            )
        if not approved:
            raise ValidationError(
                "Final hold-out evaluation requires deterministic validation and Critic GO."
            )
        if not critic_is_genuine:
            raise ValidationError(
                "A genuine LLM Critic approval is required for final evaluation."
            )
        if not X_holdout.index.equals(y_holdout.index):
            raise ValidationError("Hold-out features and labels must have matching rows.")

        self._evaluated_experiments.add(experiment_id)
        selected_pipeline.fit(X_train, y_train)
        baseline_pipeline.fit(X_train, y_train)
        selected_predictions = selected_pipeline.predict(X_holdout)
        baseline_predictions = baseline_pipeline.predict(X_holdout)
        selected_scores = _positive_scores(selected_pipeline, X_holdout)
        baseline_scores = _positive_scores(baseline_pipeline, X_holdout)
        return {
            "selected_model": metric_values(
                y_holdout, selected_predictions, selected_scores
            ),
            "dummy_baseline": metric_values(
                y_holdout, baseline_predictions, baseline_scores
            ),
            "confusion_matrix": confusion_matrix(
                y_holdout, selected_predictions, labels=[0, 1]
            ).tolist(),
            "y_true": np.asarray(y_holdout, dtype=int).tolist(),
            "y_score": selected_scores.astype(float).tolist(),
            "y_prediction": np.asarray(selected_predictions, dtype=int).tolist(),
        }
