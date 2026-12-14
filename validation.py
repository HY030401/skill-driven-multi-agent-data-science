"""Deterministic policy checks for the Titanic experiment."""

from __future__ import annotations

import math
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import uuid4

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "survived"
APPROVED_FEATURES = ("pclass", "sex", "age", "sibsp", "parch", "fare", "embarked")
FORBIDDEN_FEATURES = frozenset(
    {
        "survived",
        "alive",
        "boat",
        "body",
        "name",
        "ticket",
        "cabin",
        "who",
        "adult_male",
        "class",
        "embark_town",
        "passengerid",
        "passenger_id",
    }
)
REQUIRED_METRICS = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "balanced_accuracy",
)
REQUIRED_MODELS = frozenset(
    {"dummy_baseline", "logistic_regression", "random_forest"}
)
AGENT_TOOL_NAMES = frozenset(
    {
        "summarize_missingness",
        "summarize_feature_types",
        "select_best_by_f1",
        "validate_experiment",
    }
)
FORBIDDEN_AGENT_TOOL_NAMES = frozenset(
    {"read_holdout", "get_holdout_data", "evaluate_holdout", "read_test_labels"}
)


class ValidationError(ValueError):
    """Raised when an experiment violates a deterministic safeguard."""


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    checks: Mapping[str, bool]
    errors: tuple[str, ...]


def validate_features(features: Sequence[str], target: str = TARGET) -> None:
    if not features:
        raise ValidationError("At least one input feature is required.")
    if len(set(features)) != len(features):
        raise ValidationError("Input features must not contain duplicates.")
    if target in features:
        raise ValidationError(f"Target column {target!r} cannot be an input feature.")

    forbidden = sorted(set(features).intersection(FORBIDDEN_FEATURES))
    if forbidden:
        raise ValidationError(
            "Outcome-derived or identifier features are prohibited: "
            + ", ".join(forbidden)
        )
    unapproved = sorted(set(features).difference(APPROVED_FEATURES))
    if unapproved:
        raise ValidationError("Unapproved input features: " + ", ".join(unapproved))


def validate_split_ids(
    train_ids: Sequence[Any], holdout_ids: Sequence[Any]
) -> None:
    if len(set(train_ids)) != len(train_ids):
        raise ValidationError("Training row identifiers are not unique.")
    if len(set(holdout_ids)) != len(holdout_ids):
        raise ValidationError("Hold-out row identifiers are not unique.")
    overlap = set(train_ids).intersection(holdout_ids)
    if overlap:
        raise ValidationError(
            f"Training and hold-out row identifiers overlap ({len(overlap)} rows)."
        )


def validate_pipeline_configuration(
    pipelines: Mapping[str, Any], features: Sequence[str]
) -> None:
    validate_features(features)
    missing_models = REQUIRED_MODELS.difference(pipelines)
    if missing_models:
        raise ValidationError(
            "Required model pipelines are missing: " + ", ".join(sorted(missing_models))
        )

    for model_name in REQUIRED_MODELS:
        pipeline = pipelines[model_name]
        if not isinstance(pipeline, Pipeline):
            raise ValidationError(f"{model_name} must be a scikit-learn Pipeline.")
        if not pipeline.steps:
            raise ValidationError(f"{model_name} pipeline must not be empty.")
        if model_name == "dummy_baseline":
            if (
                len(pipeline.steps) != 1
                or not isinstance(pipeline.named_steps.get("model"), DummyClassifier)
                or pipeline.named_steps["model"].strategy != "most_frequent"
            ):
                raise ValidationError(
                    "dummy_baseline must use DummyClassifier(strategy='most_frequent')."
                )
            continue
        if [name for name, _ in pipeline.steps] != ["preprocess", "model"]:
            raise ValidationError(
                f"{model_name} must apply preprocessing inside its Pipeline."
            )
        preprocessor = pipeline.named_steps["preprocess"]
        if not isinstance(preprocessor, ColumnTransformer):
            raise ValidationError(
                f"{model_name} preprocessing must use ColumnTransformer."
            )
        configured_columns = {
            column
            for _, _, columns in preprocessor.transformers
            if isinstance(columns, (list, tuple))
            for column in columns
        }
        if configured_columns != set(features):
            raise ValidationError(
                f"{model_name} preprocessing columns do not match approved features."
            )
        expected_model = (
            LogisticRegression
            if model_name == "logistic_regression"
            else RandomForestClassifier
        )
        if not isinstance(pipeline.named_steps["model"], expected_model):
            raise ValidationError(
                f"{model_name} uses an unexpected classifier configuration."
            )
        if preprocessor.remainder != "drop":
            raise ValidationError(f"{model_name} must drop unapproved columns.")
        transformers = {
            name: (transformer, columns)
            for name, transformer, columns in preprocessor.transformers
        }
        expected_transformers = {"numeric", "categorical"}
        present_transformers = {
            name
            for name, (_, columns) in transformers.items()
            if isinstance(columns, (list, tuple)) and len(columns) > 0
        }
        if present_transformers != expected_transformers:
            raise ValidationError(
                f"{model_name} must configure numeric and categorical preprocessing."
            )
        numeric_columns = set(transformers["numeric"][1])
        categorical_columns = set(transformers["categorical"][1])
        if (
            numeric_columns.union(categorical_columns) != set(features)
            or numeric_columns.intersection(categorical_columns)
        ):
            raise ValidationError(
                f"{model_name} numeric and categorical features must partition inputs."
            )
        for name, (transformer, columns) in transformers.items():
            if not isinstance(columns, (list, tuple)):
                raise ValidationError(
                    f"{model_name} {name} preprocessing columns must be explicit."
                )
            if name not in expected_transformers or not columns:
                continue
            if not isinstance(transformer, Pipeline):
                raise ValidationError(
                    f"{model_name} {name} preprocessing must be a Pipeline."
                )
            if not isinstance(transformer.named_steps.get("imputer"), SimpleImputer):
                raise ValidationError(
                    f"{model_name} {name} preprocessing requires in-pipeline imputation."
                )
            if name == "numeric":
                if set(columns) != numeric_columns:
                    raise ValidationError(
                        f"{model_name} numeric columns do not match their transformer."
                    )
                if transformer.named_steps["imputer"].strategy != "median":
                    raise ValidationError(
                        f"{model_name} numeric imputation must use the median."
                    )
                if model_name == "logistic_regression" and not isinstance(
                    transformer.named_steps.get("scaler"), StandardScaler
                ):
                    raise ValidationError(
                        "LogisticRegression numeric features must be scaled."
                    )
            elif name == "categorical":
                if set(columns) != categorical_columns:
                    raise ValidationError(
                        f"{model_name} categorical columns do not match their transformer."
                    )
                if transformer.named_steps["imputer"].strategy != "most_frequent":
                    raise ValidationError(
                        f"{model_name} categorical imputation must use the mode."
                    )
                encoder = transformer.named_steps.get("encoder")
                if not isinstance(encoder, OneHotEncoder) or encoder.handle_unknown != "ignore":
                    raise ValidationError(
                        f"{model_name} categorical features require safe one-hot encoding."
                    )


def validate_cv_results(cv_results: Mapping[str, Mapping[str, Any]]) -> None:
    missing_models = REQUIRED_MODELS.difference(cv_results)
    if missing_models:
        raise ValidationError(
            "Cross-validation results are missing required models: "
            + ", ".join(sorted(missing_models))
        )
    for model_name in sorted(REQUIRED_MODELS):
        missing_metrics = []
        for metric in REQUIRED_METRICS:
            mean_key, std_key = f"{metric}_mean", f"{metric}_std"
            if mean_key not in cv_results[model_name] or std_key not in cv_results[model_name]:
                missing_metrics.append(metric)
                continue
            try:
                mean_value = float(cv_results[model_name][mean_key])
                std_value = float(cv_results[model_name][std_key])
            except (TypeError, ValueError):
                missing_metrics.append(metric)
                continue
            if (
                not math.isfinite(mean_value)
                or not math.isfinite(std_value)
                or not 0 <= mean_value <= 1
                or not 0 <= std_value <= 1
            ):
                missing_metrics.append(metric)
        if missing_metrics:
            raise ValidationError(
                f"{model_name} is missing required CV metrics: "
                + ", ".join(missing_metrics)
            )


def validate_experiment(
    *,
    features: Sequence[str],
    pipelines: Mapping[str, Any],
    cv_results: Mapping[str, Mapping[str, Any]],
    train_ids: Sequence[Any],
    holdout_ids: Sequence[Any],
) -> ValidationResult:
    checks: dict[str, bool] = {}
    errors: list[str] = []
    validators = (
        ("approved_features", lambda: validate_features(features)),
        ("disjoint_split", lambda: validate_split_ids(train_ids, holdout_ids)),
        (
            "pipeline_configuration",
            lambda: validate_pipeline_configuration(pipelines, features),
        ),
        ("baseline_and_metrics", lambda: validate_cv_results(cv_results)),
    )
    for check_name, validator in validators:
        try:
            validator()
        except ValidationError as error:
            checks[check_name] = False
            errors.append(str(error))
        else:
            checks[check_name] = True
    return ValidationResult(
        passed=all(checks.values()),
        checks=checks,
        errors=tuple(errors),
    )


def dispatch_agent_tool(
    tool_name: str,
    arguments: Mapping[str, Any],
    tool_registry: Mapping[str, Any],
) -> Any:
    if tool_name in FORBIDDEN_AGENT_TOOL_NAMES or tool_name not in AGENT_TOOL_NAMES:
        raise PermissionError(f"Agent tool {tool_name!r} is not available.")
    function = tool_registry.get(tool_name)
    if function is None:
        raise PermissionError(f"Agent tool {tool_name!r} is not registered.")
    return function(**dict(arguments))


def select_best_by_f1(
    cv_results: Mapping[str, Mapping[str, Any]], recommendation: str
) -> str:
    validate_cv_results(cv_results)
    candidates = ("logistic_regression", "random_forest")
    best_model = max(candidates, key=lambda name: cv_results[name]["f1_mean"])
    if recommendation != best_model:
        raise ValidationError(
            f"Agent recommendation {recommendation!r} does not match the "
            f"training-CV F1 winner {best_model!r}."
        )
    return best_model


def assert_agent_payload_safe(payload: Mapping[str, Any]) -> None:
    forbidden_keys = {
        "holdout",
        "holdout_data",
        "holdout_rows",
        "holdout_labels",
        "test_data",
        "test_rows",
        "test_labels",
        "x_holdout",
        "y_holdout",
        "x_test",
        "y_test",
    }

    def inspect(value: Any, path: str) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                normalized = str(key).lower()
                if normalized in forbidden_keys:
                    raise PermissionError(
                        f"Agent context contains prohibited hold-out field {path}.{key}."
                    )
                inspect(child, f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                inspect(child, f"{path}[{index}]")

    inspect(payload, "context")


def hash_row_ids(row_ids: Sequence[Any]) -> str:
    """Hash a sorted, stable representation without publishing the row identifiers."""
    import hashlib
    import json

    encoded = json.dumps(sorted(str(value) for value in row_ids), separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def claim_holdout_evaluation(
    ledger_path: Path,
    *,
    experiment_id: str,
    dataset_sha256: str,
    train_row_ids_sha256: str,
    holdout_row_ids_sha256: str,
) -> None:
    if ledger_path.exists():
        try:
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValidationError(
                f"Hold-out evaluation ledger is invalid: {ledger_path}"
            ) from error
        if not isinstance(ledger, dict) or not isinstance(
            ledger.get("evaluations"), list
        ):
            raise ValidationError(
                f"Hold-out evaluation ledger has an invalid structure: {ledger_path}"
            )
        if not all(
            isinstance(evaluation, dict) for evaluation in ledger["evaluations"]
        ):
            raise ValidationError(
                f"Hold-out evaluation ledger entries are invalid: {ledger_path}"
            )
    else:
        ledger = {"evaluations": []}

    for existing in ledger["evaluations"]:
        same_split = (
            existing.get("dataset_sha256") == dataset_sha256
            and existing.get("train_row_ids_sha256") == train_row_ids_sha256
            and existing.get("holdout_row_ids_sha256") == holdout_row_ids_sha256
        )
        if existing.get("experiment_id") == experiment_id or same_split:
            raise ValidationError(
                "Final hold-out evaluation is already claimed or completed for "
                f"this dataset/split by experiment {existing.get('experiment_id')}."
            )

    ledger["evaluations"].append(
        {
            "experiment_id": experiment_id,
            "dataset_sha256": dataset_sha256,
            "train_row_ids_sha256": train_row_ids_sha256,
            "holdout_row_ids_sha256": holdout_row_ids_sha256,
            "status": "claimed",
        }
    )
    _write_holdout_ledger(ledger_path, ledger)


def complete_holdout_evaluation(ledger_path: Path, experiment_id: str) -> None:
    if not ledger_path.exists():
        raise ValidationError("Cannot complete an unclaimed hold-out evaluation.")
    try:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValidationError(
            f"Hold-out evaluation ledger is invalid: {ledger_path}"
        ) from error
    if not isinstance(ledger, dict) or not isinstance(
        ledger.get("evaluations"), list
    ):
        raise ValidationError(
            f"Hold-out evaluation ledger has an invalid structure: {ledger_path}"
        )
    for evaluation in ledger.get("evaluations", []):
        if evaluation.get("experiment_id") == experiment_id:
            if evaluation.get("status") != "claimed":
                raise ValidationError(
                    f"Hold-out evaluation {experiment_id} is not in claimed state."
                )
            evaluation["status"] = "completed"
            _write_holdout_ledger(ledger_path, ledger)
            return
    raise ValidationError(f"Hold-out evaluation {experiment_id} was not claimed.")


def _write_holdout_ledger(ledger_path: Path, ledger: Mapping[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = ledger_path.with_name(
        f"{ledger_path.name}.{uuid4().hex}.tmp"
    )
    try:
        temporary_path.write_text(
            json.dumps(ledger, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, ledger_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def require_approved_final_evaluation(
    *, critic_decision: str, deterministic_validation: ValidationResult
) -> None:
    if not deterministic_validation.passed:
        raise ValidationError(
            "Final evaluation is blocked by deterministic validation: "
            + "; ".join(deterministic_validation.errors)
        )
    if critic_decision != "GO":
        raise ValidationError("Final evaluation requires a Critic GO decision.")
