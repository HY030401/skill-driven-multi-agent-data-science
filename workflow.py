"""Training-only multi-agent workflow and gated final artifact generation."""

from __future__ import annotations

import csv
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from agents import AgentTeam, CompletionBackend
from data_tools import (
    DATASET_URL,
    DATASET_VERSION,
    DataSplit,
    execute_eda_tool,
    load_titanic,
    profile_training_data,
    stratified_split,
    write_json,
)
from model_tools import (
    FinalHoldoutEvaluator,
    build_pipelines,
    cross_validate_models,
)
from validation import (
    ValidationError,
    claim_holdout_evaluation,
    complete_holdout_evaluation,
    select_best_by_f1,
    hash_row_ids,
    require_approved_final_evaluation,
    validate_experiment,
)


MODEL_CONFIGS = {
    "dummy_baseline": {"strategy": "most_frequent"},
    "logistic_regression": {"max_iter": 1000, "random_state": 42},
    "random_forest": {
        "n_estimators": 100,
        "max_depth": 5,
        "random_state": 42,
        "n_jobs": 1,
    },
}


def _new_run_directory(artifacts_root: Path) -> tuple[str, Path]:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment_id = f"{timestamp}-{uuid.uuid4().hex[:8]}"
    run_directory = artifacts_root / experiment_id
    run_directory.mkdir(parents=True, exist_ok=False)
    return experiment_id, run_directory


def _write_split_manifest(
    path: Path, split: DataSplit, *, dataset_sha256: str
) -> None:
    write_json(
        path,
        {
            "dataset_sha256": dataset_sha256,
            "split_strategy": "train_test_split(stratify=survived)",
            "train_fraction": 0.8,
            "holdout_fraction": 0.2,
            "random_state": 42,
            "train_rows": len(split.train_ids),
            "holdout_rows": len(split.holdout_ids),
            "train_row_ids_sha256": hash_row_ids(split.train_ids),
            "holdout_row_ids_sha256": hash_row_ids(split.holdout_ids),
            "row_ids_disjoint": not set(split.train_ids).intersection(
                split.holdout_ids
            ),
            "holdout_rows_or_labels_shared_with_agents": False,
        },
    )


def _write_eda_report(path: Path, profile: Mapping[str, Any]) -> None:
    lines = [
        "# Training-only EDA report",
        "",
        f"- Scope: `{profile['data_scope']}`",
        f"- Training rows: {profile['rows']}",
        f"- Duplicate training rows (features plus target): "
        f"{profile['duplicate_training_rows']}",
        "",
        "## Feature profile",
        "",
        "| Feature | Type | Missing | Missing fraction |",
        "|---|---|---:|---:|",
    ]
    for column, feature_type in profile["feature_types"].items():
        missing = profile["missing_values"][column]
        lines.append(
            f"| {column} | {feature_type} | {missing['count']} | "
            f"{missing['fraction']:.4f} |"
        )
    lines.extend(["", "## Training target counts", "", "| Survival | Rows |", "|---:|---:|"])
    lines.extend(
        f"| {label} | {count} |"
        for label, count in profile["target_distribution"].items()
    )
    lines.extend(
        [
            "",
            "No hold-out rows or labels were used to produce this profile.",
            "Duplicate passengers or related-family members can still cross a "
            "random row split; this limitation is documented in the project README.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_cv_results(path: Path, results: Mapping[str, Mapping[str, float]]) -> None:
    columns = ["model"]
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "balanced_accuracy"):
        columns.extend((f"{metric}_mean", f"{metric}_std"))
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=columns)
        writer.writeheader()
        for model_name, scores in results.items():
            writer.writerow({"model": model_name, **scores})


def _make_eda_plot(path: Path, profile: Mapping[str, Any]) -> None:
    missing = profile["missing_values"]
    columns = list(missing)
    values = [missing[column]["count"] for column in columns]
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.bar(columns, values, color="#4472C4")
    axis.set(title="Training-partition missing values", ylabel="Missing cells")
    axis.tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _make_model_comparison(path: Path, results: Mapping[str, Mapping[str, float]]) -> None:
    names = list(results)
    means = [results[name]["f1_mean"] for name in names]
    deviations = [results[name]["f1_std"] for name in names]
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.bar(names, means, yerr=deviations, capsize=4, color="#4472C4")
    axis.set(title="Training-only 5-fold CV F1", ylabel="Mean F1", ylim=(0, 1))
    axis.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _write_final_plots(
    output_directory: Path,
    *,
    y_true: list[int],
    y_score: list[float],
    y_prediction: list[int],
) -> None:
    fig, axis = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_prediction, labels=[0, 1], ax=axis, colorbar=False
    )
    axis.set_title("Untouched hold-out confusion matrix")
    fig.tight_layout()
    fig.savefig(output_directory / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_true, y_score, ax=axis)
    axis.set_title("Untouched hold-out ROC curve")
    fig.tight_layout()
    fig.savefig(output_directory / "roc_curve.png", dpi=140)
    plt.close(fig)


def _write_final_report(
    path: Path,
    *,
    experiment_id: str,
    source_version: str,
    cv_results: Mapping[str, Mapping[str, float]],
    critic_report: Mapping[str, Any],
    final_metrics: Mapping[str, Any] | None,
    blocked_reason: str | None,
) -> None:
    lines = [
        "# Titanic experiment report",
        "",
        f"- Experiment: `{experiment_id}`",
        f"- Dataset version: `{source_version}`",
        f"- Critic decision: **{critic_report['decision']}**",
        "- Model selection metric: 5-fold training-only mean F1",
        "",
        "## Training-only cross-validation",
        "",
        "| Model | F1 mean | F1 std | Accuracy mean | Precision mean | Recall mean | "
        "ROC-AUC mean | Balanced accuracy mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_name, metrics in cv_results.items():
        lines.append(
            f"| {model_name} | {metrics['f1_mean']:.4f} | {metrics['f1_std']:.4f} | "
            f"{metrics['accuracy_mean']:.4f} | {metrics['precision_mean']:.4f} | "
            f"{metrics['recall_mean']:.4f} | {metrics['roc_auc_mean']:.4f} | "
            f"{metrics['balanced_accuracy_mean']:.4f} |"
        )
    lines.extend(["", "## Final hold-out evaluation", ""])
    if final_metrics is None:
        lines.append(f"Not performed. {blocked_reason}")
    else:
        lines.extend(
            [
                f"Selected model: `{final_metrics['selected_model_name']}`.",
                "",
                "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Balanced accuracy |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for model_name in ("selected_model", "dummy_baseline"):
            metrics = final_metrics[model_name]
            label = final_metrics["selected_model_name"] if model_name == "selected_model" else model_name
            lines.append(
                f"| {label} | {metrics['accuracy']:.4f} | {metrics['precision']:.4f} | "
                f"{metrics['recall']:.4f} | {metrics['f1']:.4f} | "
                f"{metrics['roc_auc']:.4f} | {metrics['balanced_accuracy']:.4f} |"
            )
    lines.extend(
        [
            "",
            "Agents received training-only profiles and CV results; no hold-out rows, "
            "labels, or evaluation metrics entered agent context.",
            "Titanic is public and may be familiar to LLMs. These safeguards address "
            "the implemented workflow, not every possible form of reward hacking.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_experiment(
    *,
    backend: CompletionBackend,
    project_root: Path,
    artifacts_root: Path,
) -> tuple[str, Path]:
    experiment_id, run_directory = _new_run_directory(artifacts_root)
    dataset_path = project_root / "data" / "titanic.csv"
    frame, dataset_sha256 = load_titanic(dataset_path)
    split = stratified_split(frame)
    profile = profile_training_data(split.X_train, split.y_train)
    pipelines = build_pipelines(split.X_train)
    cv_results = cross_validate_models(pipelines, split.X_train, split.y_train)

    _write_split_manifest(
        run_directory / "split_manifest.json", split, dataset_sha256=dataset_sha256
    )
    write_json(run_directory / "data_profile.json", profile)
    _write_eda_report(run_directory / "eda_report.md", profile)
    _write_cv_results(run_directory / "cv_results.csv", cv_results)
    _make_eda_plot(run_directory / "eda_missingness.png", profile)
    _make_model_comparison(run_directory / "model_comparison.png", cv_results)

    config: dict[str, Any] = {
        "experiment_id": experiment_id,
        "dataset": {
            "source": DATASET_URL,
            "version": DATASET_VERSION,
            "sha256": dataset_sha256,
        },
        "target": "survived",
        "features": list(split.X_train.columns),
        "split": {
            "test_size": 0.2,
            "stratified": True,
            "random_state": 42,
        },
        "cross_validation": {
            "folds": 5,
            "stratified": True,
            "shuffle": True,
            "random_state": 42,
            "selection_metric": "f1",
        },
        "models": MODEL_CONFIGS,
        "preprocessing": {
            "numeric_imputation": "median, fitted inside each CV pipeline",
            "categorical_imputation": "most_frequent, fitted inside each CV pipeline",
            "categorical_encoding": "OneHotEncoder(handle_unknown='ignore')",
            "numeric_scaling": "StandardScaler for LogisticRegression",
            "preprocessing_container": "sklearn ColumnTransformer inside Pipeline",
        },
        "llm_provider": backend.provider,
        "genuine_llm": backend.genuine,
        "holdout_configuration_frozen": False,
    }
    write_json(run_directory / "experiment_config.json", config)

    def validate_current_experiment():
        return validate_experiment(
            features=tuple(split.X_train.columns),
            pipelines=pipelines,
            cv_results=cv_results,
            train_ids=split.train_ids,
            holdout_ids=split.holdout_ids,
        )

    tool_registry = {
        "summarize_missingness": lambda profile: execute_eda_tool(
            "summarize_missingness", profile
        ),
        "summarize_feature_types": lambda profile: execute_eda_tool(
            "summarize_feature_types", profile
        ),
        "select_best_by_f1": select_best_by_f1,
        "validate_experiment": validate_current_experiment,
    }
    team = AgentTeam(
        backend=backend,
        log_path=run_directory / "agent_log.jsonl",
        tool_registry=tool_registry,
    )
    analyst_result = team.run_analyst(profile)
    scientist_result = team.run_scientist(analyst_result, cv_results)
    critic_report, validation = team.run_critic(
        analyst_result=analyst_result,
        scientist_result=scientist_result,
        cv_results=cv_results,
        features=tuple(split.X_train.columns),
        experiment_config=config,
    )
    write_json(run_directory / "critic_report.json", critic_report)

    final_metrics = None
    blocked_reason = None
    if not validation.passed:
        blocked_reason = "Deterministic validation did not pass; no final evaluation ran."
    elif critic_report["decision"] != "GO":
        blocked_reason = "The Critic did not approve the experiment; no final evaluation ran."
    elif not backend.genuine:
        blocked_reason = "Mock agents cannot approve final hold-out evaluation."
    else:
        require_approved_final_evaluation(
            critic_decision=critic_report["decision"],
            deterministic_validation=validation,
        )
        selected_name = scientist_result["selected_model"]
        config["selected_model"] = selected_name
        config["holdout_configuration_frozen"] = True
        write_json(run_directory / "experiment_config.json", config)
        ledger_path = artifacts_root / "holdout_evaluation_ledger.json"
        try:
            claim_holdout_evaluation(
                ledger_path,
                experiment_id=experiment_id,
                dataset_sha256=dataset_sha256,
                train_row_ids_sha256=hash_row_ids(split.train_ids),
                holdout_row_ids_sha256=hash_row_ids(split.holdout_ids),
            )
        except ValidationError as error:
            blocked_reason = str(error)
        else:
            holdout_result = FinalHoldoutEvaluator().evaluate(
                experiment_id=experiment_id,
                selected_pipeline=pipelines[selected_name],
                baseline_pipeline=pipelines["dummy_baseline"],
                X_train=split.X_train,
                y_train=split.y_train,
                X_holdout=split.X_holdout,
                y_holdout=split.y_holdout,
                approved=True,
                critic_is_genuine=backend.genuine,
            )
            complete_holdout_evaluation(ledger_path, experiment_id)
            final_metrics = {
                "experiment_id": experiment_id,
                "selected_model_name": selected_name,
                "holdout_rows": len(split.holdout_ids),
                "selected_model": holdout_result["selected_model"],
                "dummy_baseline": holdout_result["dummy_baseline"],
            }
            write_json(run_directory / "final_metrics.json", final_metrics)
            _write_final_plots(
                run_directory,
                y_true=holdout_result["y_true"],
                y_score=holdout_result["y_score"],
                y_prediction=holdout_result["y_prediction"],
            )
    _write_final_report(
        run_directory / "final_report.md",
        experiment_id=experiment_id,
        source_version=DATASET_VERSION,
        cv_results=cv_results,
        critic_report=critic_report,
        final_metrics=final_metrics,
        blocked_reason=blocked_reason,
    )
    return experiment_id, run_directory
