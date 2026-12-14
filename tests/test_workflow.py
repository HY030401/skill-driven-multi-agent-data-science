from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from agents import AgentTeam
from data_tools import DEFAULT_FEATURES, profile_training_data, stratified_split
from model_tools import build_pipelines, cross_validate_models
from tests.test_validation import synthetic_titanic
from validation import ValidationResult, select_best_by_f1, validate_experiment


class MockBackend:
    provider = "explicit-test-mock"
    genuine = False

    def verify_available(self) -> None:
        return None

    def complete(
        self,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        response_schema: Mapping[str, Any],
    ) -> dict[str, Any]:
        if "training_profile" in user_payload:
            profile = user_payload["training_profile"]
            return {
                "numeric_features": [
                    name
                    for name, kind in profile["feature_types"].items()
                    if kind == "numeric"
                ],
                "categorical_features": [
                    name
                    for name, kind in profile["feature_types"].items()
                    if kind == "categorical"
                ],
                "numeric_imputer": "median",
                "categorical_imputer": "most_frequent",
                "tool_requests": [
                    "summarize_missingness",
                    "summarize_feature_types",
                ],
            }
        if "candidate_models" in user_payload:
            results = user_payload["training_cross_validation"]
            recommendation = max(
                ("logistic_regression", "random_forest"),
                key=lambda model: results[model]["f1_mean"],
            )
            return {
                "recommended_model": recommendation,
                "tool_requests": ["select_best_by_f1"],
            }
        if "deterministic_validation" in user_payload:
            return {
                "decision": "GO",
            }
        if "validation_tool_available" in user_payload:
            return {"tool_requests": ["validate_experiment"]}
        raise AssertionError("Unexpected mock-agent payload.")


def test_valid_training_only_multi_agent_workflow_passes(tmp_path: Path) -> None:
    split = stratified_split(synthetic_titanic())
    profile = profile_training_data(split.X_train, split.y_train)
    pipelines = build_pipelines(split.X_train)
    cv_results = cross_validate_models(pipelines, split.X_train, split.y_train)
    expected_model = select_best_by_f1(
        cv_results,
        max(
            ("logistic_regression", "random_forest"),
            key=lambda model: cv_results[model]["f1_mean"],
        ),
    )

    def audit():
        return validate_experiment(
            features=DEFAULT_FEATURES,
            pipelines=pipelines,
            cv_results=cv_results,
            train_ids=split.train_ids,
            holdout_ids=split.holdout_ids,
        )

    from data_tools import execute_eda_tool

    team = AgentTeam(
        backend=MockBackend(),
        log_path=tmp_path / "agent_log.jsonl",
        tool_registry={
            "summarize_missingness": lambda profile: execute_eda_tool(
                "summarize_missingness", profile
            ),
            "summarize_feature_types": lambda profile: execute_eda_tool(
                "summarize_feature_types", profile
            ),
            "select_best_by_f1": select_best_by_f1,
            "validate_experiment": audit,
        },
    )
    analyst = team.run_analyst(profile)
    scientist = team.run_scientist(analyst, cv_results)
    critic, validation = team.run_critic(
        analyst_result=analyst,
        scientist_result=scientist,
        cv_results=cv_results,
        features=DEFAULT_FEATURES,
        experiment_config={"models": ["dummy_baseline", "logistic_regression", "random_forest"]},
    )

    assert validation.passed
    assert scientist["selected_model"] == expected_model
    assert critic["decision"] == "GO"
    assert critic["genuine_llm"] is False
    assert "tool_results" in analyst
    log_entries = [
        json.loads(line)
        for line in (tmp_path / "agent_log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {entry["agent_name"] for entry in log_entries} == {
        "Data Analyst",
        "ML Scientist",
        "Critic",
    }
    assert any(entry["tool_calls"] for entry in log_entries)
    logged_skills = {
        skill["path"]: skill["sha256"]
        for entry in log_entries
        for skill in entry["skill_files"]
    }
    expected_skills = {
        "skills/data-analysis/SKILL.md",
        "skills/model-training/SKILL.md",
        "skills/leakage-audit/SKILL.md",
        "skills/evaluation/SKILL.md",
    }
    assert set(logged_skills) == expected_skills
    for skill_path, digest in logged_skills.items():
        content = (Path(__file__).parents[1] / skill_path).read_bytes()
        assert hashlib.sha256(content).hexdigest() == digest


def test_critic_cannot_override_failed_deterministic_check(tmp_path: Path) -> None:
    failure = ValidationResult(
        passed=False,
        checks={"approved_features": False},
        errors=("Outcome-derived feature detected.",),
    )
    team = AgentTeam(
        backend=MockBackend(),
        log_path=tmp_path / "critic_log.jsonl",
        tool_registry={"validate_experiment": lambda: failure},
    )
    critic, validation = team.run_critic(
        analyst_result={},
        scientist_result={},
        cv_results={},
        features=DEFAULT_FEATURES,
        experiment_config={},
    )

    assert validation.passed is False
    assert critic["llm_decision"] == "GO"
    assert critic["decision"] == "STOP"
