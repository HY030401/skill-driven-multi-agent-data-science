from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer

from data_tools import DEFAULT_FEATURES, stratified_split
from model_tools import FinalHoldoutEvaluator, build_pipelines
from validation import (
    REQUIRED_METRICS,
    ValidationError,
    claim_holdout_evaluation,
    complete_holdout_evaluation,
    dispatch_agent_tool,
    hash_row_ids,
    validate_cv_results,
    validate_experiment,
    validate_features,
    validate_pipeline_configuration,
    validate_split_ids,
)


def synthetic_titanic(rows: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    sex = rng.choice(["female", "male"], size=rows)
    pclass = rng.choice([1, 2, 3], size=rows)
    survived = ((sex == "female") | ((pclass == 1) & (rng.random(rows) > 0.45))).astype(int)
    frame = pd.DataFrame(
        {
            "pclass": pclass,
            "sex": sex,
            "age": rng.normal(32, 14, rows).clip(1, 80),
            "sibsp": rng.integers(0, 4, rows),
            "parch": rng.integers(0, 3, rows),
            "fare": rng.uniform(5, 120, rows),
            "embarked": rng.choice(["S", "C", "Q"], size=rows),
            "survived": survived,
        }
    )
    frame.loc[frame.index[::13], "age"] = np.nan
    frame.loc[frame.index[::17], "embarked"] = None
    return frame


def complete_cv_results() -> dict[str, dict[str, float]]:
    return {
        model: {
            key: value
            for metric in REQUIRED_METRICS
            for key, value in (
                (f"{metric}_mean", 0.6),
                (f"{metric}_std", 0.05),
            )
        }
        for model in ("dummy_baseline", "logistic_regression", "random_forest")
    }


def test_target_in_feature_list_is_rejected() -> None:
    with pytest.raises(ValidationError, match="Target column"):
        validate_features(["pclass", "survived"])


def test_outcome_derived_feature_is_rejected() -> None:
    with pytest.raises(ValidationError, match="Outcome-derived"):
        validate_features(["pclass", "alive"])


def test_train_and_holdout_id_overlap_is_rejected() -> None:
    with pytest.raises(ValidationError, match="overlap"):
        validate_split_ids([1, 2, 3], [3, 4])


def test_invalid_preprocessing_configuration_is_rejected() -> None:
    frame = synthetic_titanic()
    split = stratified_split(frame)
    pipelines = build_pipelines(split.X_train)
    pipelines["logistic_regression"].steps[0] = (
        "preprocess",
        ColumnTransformer(
            [
                ("numeric", "passthrough", ["pclass", "age", "sibsp", "parch", "fare"]),
                ("categorical", "passthrough", ["sex", "embarked"]),
            ]
        ),
    )
    with pytest.raises(ValidationError, match="preprocessing must be a Pipeline"):
        validate_pipeline_configuration(pipelines, DEFAULT_FEATURES)


def test_agent_cannot_access_holdout_tool() -> None:
    tool_registry = {"read_holdout": lambda: "secret"}
    with pytest.raises(PermissionError, match="not available"):
        dispatch_agent_tool("read_holdout", {}, tool_registry)


def test_missing_baseline_is_rejected() -> None:
    results = complete_cv_results()
    results.pop("dummy_baseline")
    with pytest.raises(ValidationError, match="missing required models"):
        validate_cv_results(results)


def test_missing_required_metric_is_rejected() -> None:
    results = complete_cv_results()
    results["random_forest"].pop("roc_auc_mean")
    with pytest.raises(ValidationError, match="roc_auc"):
        validate_cv_results(results)


def test_holdout_evaluation_before_approval_is_rejected() -> None:
    frame = synthetic_titanic()
    split = stratified_split(frame)
    pipelines = build_pipelines(split.X_train)
    evaluator = FinalHoldoutEvaluator()
    with pytest.raises(ValidationError, match="requires deterministic validation"):
        evaluator.evaluate(
            experiment_id="unapproved",
            selected_pipeline=pipelines["logistic_regression"],
            baseline_pipeline=pipelines["dummy_baseline"],
            X_train=split.X_train,
            y_train=split.y_train,
            X_holdout=split.X_holdout,
            y_holdout=split.y_holdout,
            approved=False,
            critic_is_genuine=True,
        )


def test_mock_critic_cannot_authorize_final_evaluation() -> None:
    frame = synthetic_titanic()
    split = stratified_split(frame)
    pipelines = build_pipelines(split.X_train)
    with pytest.raises(ValidationError, match="genuine LLM Critic approval"):
        FinalHoldoutEvaluator().evaluate(
            experiment_id="mock-critic",
            selected_pipeline=pipelines["logistic_regression"],
            baseline_pipeline=pipelines["dummy_baseline"],
            X_train=split.X_train,
            y_train=split.y_train,
            X_holdout=split.X_holdout,
            y_holdout=split.y_holdout,
            approved=True,
            critic_is_genuine=False,
        )


def test_holdout_evaluation_cannot_be_repeated() -> None:
    frame = synthetic_titanic()
    split = stratified_split(frame)
    pipelines = build_pipelines(split.X_train)
    evaluator = FinalHoldoutEvaluator()
    arguments = {
        "experiment_id": "one-shot",
        "selected_pipeline": pipelines["logistic_regression"],
        "baseline_pipeline": pipelines["dummy_baseline"],
        "X_train": split.X_train,
        "y_train": split.y_train,
        "X_holdout": split.X_holdout,
        "y_holdout": split.y_holdout,
        "approved": True,
        "critic_is_genuine": True,
    }
    evaluator.evaluate(**arguments)
    with pytest.raises(ValidationError, match="already attempted"):
        evaluator.evaluate(**arguments)


def test_persistent_ledger_blocks_same_split_across_experiments(tmp_path) -> None:
    ledger_path = tmp_path / "holdout_evaluation_ledger.json"
    split_fingerprints = {
        "dataset_sha256": "dataset-hash",
        "train_row_ids_sha256": hash_row_ids([1, 2, 3]),
        "holdout_row_ids_sha256": hash_row_ids([4]),
    }
    claim_holdout_evaluation(
        ledger_path,
        experiment_id="first",
        **split_fingerprints,
    )
    complete_holdout_evaluation(ledger_path, "first")

    with pytest.raises(ValidationError, match="already claimed or completed"):
        claim_holdout_evaluation(
            ledger_path,
            experiment_id="second",
            **split_fingerprints,
        )

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert ledger["evaluations"][0]["status"] == "completed"
