"""Three constrained agents using one selected LLM backend and runtime-loaded skills."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from validation import (
    AGENT_TOOL_NAMES,
    ValidationResult,
    assert_agent_payload_safe,
    dispatch_agent_tool,
    select_best_by_f1,
)


PROJECT_ROOT = Path(__file__).resolve().parent
ALLOWED_EDA_REQUESTS = frozenset(
    {"summarize_missingness", "summarize_feature_types"}
)
VALID_DECISIONS = frozenset({"GO", "FIX_FIRST", "STOP"})
MODEL_CHOICES = frozenset({"logistic_regression", "random_forest"})
MAX_AGENT_CORRECTIONS = 1

ANALYST_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "numeric_features": {"type": "array", "items": {"type": "string"}},
        "categorical_features": {"type": "array", "items": {"type": "string"}},
        "numeric_imputer": {"type": "string", "enum": ["median"]},
        "categorical_imputer": {
            "type": "string",
            "enum": ["most_frequent"],
        },
        "tool_requests": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": ["summarize_missingness", "summarize_feature_types"],
            },
            "minItems": 2,
            "maxItems": 2,
        },
    },
    "required": [
        "numeric_features",
        "categorical_features",
        "numeric_imputer",
        "categorical_imputer",
        "tool_requests",
    ],
    "additionalProperties": False,
}
SCIENTIST_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "recommended_model": {
            "type": "string",
            "enum": ["logistic_regression", "random_forest"],
        },
        "tool_requests": {
            "type": "array",
            "items": {"type": "string", "enum": ["select_best_by_f1"]},
            "minItems": 1,
            "maxItems": 1,
        },
    },
    "required": ["recommended_model", "tool_requests"],
    "additionalProperties": False,
}
CRITIC_TOOL_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "tool_requests": {
            "type": "array",
            "items": {"type": "string", "enum": ["validate_experiment"]},
            "minItems": 1,
            "maxItems": 1,
        }
    },
    "required": ["tool_requests"],
    "additionalProperties": False,
}
CRITIC_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["GO", "FIX_FIRST", "STOP"]},
    },
    "required": ["decision"],
    "additionalProperties": False,
}


class CompletionBackend(Protocol):
    provider: str
    genuine: bool

    def verify_available(self) -> None:
        ...

    def complete(
        self,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        response_schema: Mapping[str, Any],
    ) -> dict[str, Any]:
        ...


class HTTPCompletionBackend:
    def __init__(
        self,
        *,
        provider: str,
        model: str,
        base_url: str,
        timeout_seconds: int,
        api_key: str | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.api_key = api_key
        self.genuine = True

    def verify_available(self) -> None:
        if self.provider != "ollama":
            return
        request = urllib.request.Request(self.base_url + "/api/tags")
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                available = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"Ollama is unavailable at {self.base_url}; start an existing "
                "Ollama service and install a suitable model before running."
            ) from error
        model_names = {model.get("name") for model in available.get("models", [])}
        if self.model not in model_names:
            installed = ", ".join(sorted(name for name in model_names if name)) or "none"
            raise RuntimeError(
                f"Ollama model {self.model!r} is not installed. Available models: "
                f"{installed}. The project will not download models automatically."
            )

    def complete(
        self,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        response_schema: Mapping[str, Any],
    ) -> dict[str, Any]:
        if self.provider == "ollama":
            endpoint = self.base_url + "/api/chat"
            request_payload: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(user_payload, sort_keys=True),
                    },
                ],
                "stream": False,
                "format": dict(response_schema),
                "options": {"temperature": 0, "num_predict": 500},
            }
            if self.model.lower().startswith("qwen3"):
                request_payload["think"] = False
        elif self.provider == "openai":
            endpoint = self.base_url + "/chat/completions"
            request_payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(user_payload, sort_keys=True),
                    },
                ],
                "temperature": 0,
                "max_tokens": 700,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "agent_decision",
                        "strict": True,
                        "schema": dict(response_schema),
                    },
                },
            }
        else:
            raise ValueError(f"Unsupported LLM backend: {self.provider!r}.")

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(request_payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout_seconds
            ) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(
                f"{self.provider} returned HTTP {error.code}: {detail}"
            ) from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise RuntimeError(
                f"Unable to contact {self.provider} at {self.base_url}: {error}"
            ) from error

        try:
            if self.provider == "ollama":
                content = result["message"]["content"]
            else:
                content = result["choices"][0]["message"]["content"]
            parsed = json.loads(content)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"{self.provider} response did not contain valid JSON."
            ) from error
        if not isinstance(parsed, dict):
            raise RuntimeError(f"{self.provider} response must be a JSON object.")
        return parsed


def backend_from_environment() -> HTTPCompletionBackend:
    provider = os.environ.get("LLM_BACKEND", "ollama").strip().lower()
    timeout = int(os.environ.get("LLM_TIMEOUT_SECONDS", "120"))
    if timeout < 1 or timeout > 180:
        raise ValueError("LLM_TIMEOUT_SECONDS must be between 1 and 180.")
    if provider == "ollama":
        model = os.environ.get("OLLAMA_MODEL", "qwen3:4b").strip()
        base_url = os.environ.get(
            "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
        ).strip()
        if not model:
            raise ValueError("Set OLLAMA_MODEL to an already installed local model.")
        return HTTPCompletionBackend(
            provider=provider,
            model=model,
            base_url=base_url,
            timeout_seconds=timeout,
        )
    if provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        model = os.environ.get("OPENAI_MODEL", "").strip()
        if not api_key or not model:
            raise ValueError(
                "OpenAI requires OPENAI_API_KEY and OPENAI_MODEL; no paid API "
                "calls are made unless this backend is explicitly configured."
            )
        return HTTPCompletionBackend(
            provider=provider,
            model=model,
            base_url=os.environ.get(
                "OPENAI_BASE_URL", "https://api.openai.com/v1"
            ).strip(),
            timeout_seconds=timeout,
            api_key=api_key,
        )
    raise ValueError("LLM_BACKEND must be 'ollama' or 'openai'.")


class AgentTeam:
    def __init__(
        self,
        backend: CompletionBackend,
        log_path: Path,
        tool_registry: Mapping[str, Callable[..., Any]] | None = None,
    ) -> None:
        self.backend = backend
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.tool_registry = dict(tool_registry or {})
        self.log_path.write_text("", encoding="utf-8")

    def _skill(self, skill_id: str) -> tuple[str, str, str]:
        path = PROJECT_ROOT / "skills" / skill_id / "SKILL.md"
        raw_content = path.read_bytes()
        content = raw_content.decode("utf-8")
        digest = hashlib.sha256(raw_content).hexdigest()
        return path.relative_to(PROJECT_ROOT).as_posix(), content, digest

    def _complete(
        self,
        *,
        agent_name: str,
        skill_ids: tuple[str, ...],
        system_prompt: str,
        payload: Mapping[str, Any],
        phase: str,
        response_schema: Mapping[str, Any],
        tool_calls: list[dict[str, Any]] | None = None,
        validation_outcomes: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert_agent_payload_safe(payload)
        skills = [self._skill(skill_id) for skill_id in skill_ids]
        skill_text = "\n\n".join(
            f"--- {path} (sha256={digest}) ---\n{content}"
            for path, content, digest in skills
        )
        decision = self.backend.complete(
            f"{system_prompt}\n\nFollow these loaded skills:\n{skill_text}",
            payload,
            response_schema,
        )
        self._log(
            {
                "agent_name": agent_name,
                "phase": phase,
                "skill_files": [
                    {"path": path, "sha256": digest}
                    for path, _, digest in skills
                ],
                "provider": self.backend.provider,
                "genuine_llm": self.backend.genuine,
                "structured_decision": decision,
                "tool_calls": tool_calls or [],
                "validation_outcomes": validation_outcomes or {},
            }
        )
        return decision

    def _log(self, entry: Mapping[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")

    def run_analyst(self, profile: Mapping[str, Any]) -> dict[str, Any]:
        if profile.get("data_scope") != "training_partition_only":
            raise ValueError("Data Analyst accepts training-only profiles.")
        system_prompt = (
            "You are the Data Analyst. Return one JSON object with keys "
            "numeric_features (string array), categorical_features "
            "(string array), numeric_imputer ('median'), categorical_imputer "
            "('most_frequent'), and tool_requests (array). Request both "
            "summarize_missingness and summarize_feature_types. Do not infer metrics "
            "or write a free-text summary; the application constructs the summary "
            "from deterministic profile values."
        )
        decision = self._complete(
            agent_name="Data Analyst",
            skill_ids=("data-analysis",),
            system_prompt=system_prompt,
            payload={"training_profile": profile},
            phase="analysis",
            response_schema=ANALYST_RESPONSE_SCHEMA,
        )
        expected_keys = {
            "numeric_features",
            "categorical_features",
            "numeric_imputer",
            "categorical_imputer",
            "tool_requests",
        }
        if set(decision) != expected_keys:
            raise ValueError("Data Analyst returned an invalid structured response.")
        expected_numeric = [
            feature
            for feature, kind in profile["feature_types"].items()
            if kind == "numeric"
        ]
        expected_categorical = [
            feature
            for feature, kind in profile["feature_types"].items()
            if kind == "categorical"
        ]
        numeric_features = decision["numeric_features"]
        categorical_features = decision["categorical_features"]
        if (
            not isinstance(numeric_features, list)
            or not all(isinstance(feature, str) for feature in numeric_features)
            or len(numeric_features) != len(set(numeric_features))
            or set(numeric_features) != set(expected_numeric)
        ):
            raise ValueError("Data Analyst returned incorrect numeric feature types.")
        if (
            not isinstance(categorical_features, list)
            or not all(isinstance(feature, str) for feature in categorical_features)
            or len(categorical_features) != len(set(categorical_features))
            or set(categorical_features) != set(expected_categorical)
        ):
            raise ValueError("Data Analyst returned incorrect categorical feature types.")
        decision["numeric_features"] = expected_numeric
        decision["categorical_features"] = expected_categorical
        if decision["numeric_imputer"] != "median" or decision[
            "categorical_imputer"
        ] != "most_frequent":
            raise ValueError("Data Analyst selected an unapproved imputation strategy.")
        requests = decision["tool_requests"]
        if (
            not isinstance(requests, list)
            or not all(isinstance(tool_name, str) for tool_name in requests)
            or set(requests) != ALLOWED_EDA_REQUESTS
            or len(set(requests)) != len(requests)
        ):
            raise PermissionError(
                "Data Analyst must request both approved training-only EDA tools."
            )
        tool_results = {}
        tool_calls = []
        for tool_name in requests:
            result = dispatch_agent_tool(
                tool_name,
                {"profile": profile},
                self.tool_registry,
            )
            tool_results[tool_name] = result
            tool_calls.append({"tool": tool_name, "arguments": {}, "result": result})
        decision["tool_results"] = tool_results
        decision["summary"] = {
            "training_partition_rows": int(profile["rows"]),
            "missing_features": [
                feature
                for feature, values in profile["missing_values"].items()
                if values["count"] > 0
            ],
            "target_distribution": dict(profile["target_distribution"]),
        }
        self._log(
            {
                "agent_name": "Data Analyst",
                "phase": "eda_tool_execution",
                "skill_files": [],
                "provider": self.backend.provider,
                "genuine_llm": self.backend.genuine,
                "structured_decision": {"tool_requests": requests},
                "tool_calls": tool_calls,
                "validation_outcomes": {"allowed_tools": True},
            }
        )
        return decision

    def run_scientist(
        self,
        analyst_result: Mapping[str, Any],
        cv_results: Mapping[str, Mapping[str, float]],
    ) -> dict[str, Any]:
        payload = {
            "analyst_findings": analyst_result,
            "training_cross_validation": cv_results,
            "candidate_models": sorted(MODEL_CHOICES),
            "selection_metric": "training cross-validation mean F1",
        }
        system_prompt = (
            "You are the ML Scientist. Return a JSON object with exactly "
            "recommended_model and tool_requests. Recommend only one listed "
            "candidate. Request the select_best_by_f1 tool. Choose strictly by "
            "the largest training-only mean F1; do not repeat metric values or "
            "write a numerical rationale. Do not use hold-out data."
        )
        for correction_round in range(MAX_AGENT_CORRECTIONS + 1):
            decision = self._complete(
                agent_name="ML Scientist",
                skill_ids=("model-training",),
                system_prompt=system_prompt,
                payload=payload,
                phase="model_selection" if correction_round == 0 else "one_correction",
                response_schema=SCIENTIST_RESPONSE_SCHEMA,
            )
            if set(decision) != {"recommended_model", "tool_requests"}:
                raise ValueError("ML Scientist returned an invalid structured response.")
            recommendation = decision["recommended_model"]
            if not isinstance(recommendation, str) or recommendation not in MODEL_CHOICES:
                raise ValueError("ML Scientist recommended an unavailable model.")
            if decision["tool_requests"] != ["select_best_by_f1"]:
                raise PermissionError("ML Scientist requested an unavailable model tool.")
            if "select_best_by_f1" not in AGENT_TOOL_NAMES:
                raise PermissionError("Model selection tool is not allow-listed.")
            try:
                selected = dispatch_agent_tool(
                    "select_best_by_f1",
                    {
                        "cv_results": cv_results,
                        "recommendation": recommendation,
                    },
                    self.tool_registry,
                )
            except ValueError as error:
                self._log(
                    {
                        "agent_name": "ML Scientist",
                        "phase": "model_selection_tool",
                        "skill_files": [],
                        "provider": self.backend.provider,
                        "genuine_llm": self.backend.genuine,
                        "structured_decision": decision,
                        "tool_calls": [
                            {
                                "tool": "select_best_by_f1",
                                "arguments": {"recommendation": recommendation},
                                "error": str(error),
                            }
                        ],
                        "validation_outcomes": {"recommendation_matches_f1": False},
                    }
                )
                if correction_round == MAX_AGENT_CORRECTIONS:
                    raise
                payload = {
                    **payload,
                    "selection_error": str(error),
                    "correction_round_remaining": 1,
                }
                continue
            decision["selected_model"] = selected
            decision["rationale"] = (
                "The deterministic tool confirmed the highest training-only "
                "cross-validation mean F1 candidate."
            )
            self._log(
                {
                    "agent_name": "ML Scientist",
                    "phase": "model_selection_tool",
                    "skill_files": [],
                    "provider": self.backend.provider,
                    "genuine_llm": self.backend.genuine,
                    "structured_decision": decision,
                    "tool_calls": [
                        {
                            "tool": "select_best_by_f1",
                            "arguments": {"recommendation": recommendation},
                            "result": selected,
                        }
                    ],
                    "validation_outcomes": {"recommendation_matches_f1": True},
                }
            )
            return decision
        raise RuntimeError("ML Scientist exceeded the one-correction limit.")

    def run_critic(
        self,
        *,
        analyst_result: Mapping[str, Any],
        scientist_result: Mapping[str, Any],
        cv_results: Mapping[str, Mapping[str, float]],
        features: tuple[str, ...],
        experiment_config: Mapping[str, Any],
    ) -> tuple[dict[str, Any], ValidationResult]:
        payload: dict[str, Any] = {
            "analyst_findings": analyst_result,
            "scientist_decision": scientist_result,
            "training_cross_validation": cv_results,
            "feature_names": list(features),
            "experiment_configuration": experiment_config,
            "validation_tool_available": "validate_experiment",
        }
        first = self._complete(
            agent_name="Critic",
            skill_ids=("leakage-audit", "evaluation"),
            system_prompt=(
                "You are the Critic. First return JSON with exactly "
                "tool_requests. Request only validate_experiment. You have no "
                "hold-out data or hold-out evaluation tool."
            ),
            payload=payload,
            phase="audit_tool_request",
            response_schema=CRITIC_TOOL_RESPONSE_SCHEMA,
        )
        if first != {"tool_requests": ["validate_experiment"]}:
            raise PermissionError("Critic requested an unavailable audit tool.")
        validation_result = dispatch_agent_tool(
            "validate_experiment", {}, self.tool_registry
        )
        if not isinstance(validation_result, ValidationResult):
            raise TypeError("The deterministic audit tool returned an invalid result.")
        tool_result = {
            "passed": validation_result.passed,
            "checks": dict(validation_result.checks),
            "errors": list(validation_result.errors),
        }
        self._log(
            {
                "agent_name": "Critic",
                "phase": "deterministic_audit_tool",
                "skill_files": [],
                "provider": self.backend.provider,
                "genuine_llm": self.backend.genuine,
                "structured_decision": first,
                "tool_calls": [
                    {
                        "tool": "validate_experiment",
                        "arguments": {},
                        "result": tool_result,
                    }
                ],
                "validation_outcomes": tool_result,
            }
        )
        payload["deterministic_validation"] = tool_result
        second = self._complete(
            agent_name="Critic",
            skill_ids=("leakage-audit", "evaluation"),
            system_prompt=(
                "Review all available training-only evidence and the deterministic "
                "audit result. Return JSON with exactly one field: decision, set "
                "to GO, FIX_FIRST, or STOP. Do not include findings, risks, metric "
                "values, or other free text; the application renders evidence "
                "from deterministic results. "
                "Never override a failed deterministic check. Do not request or "
                "infer any hold-out metrics."
            ),
            payload=payload,
            phase="final_decision",
            response_schema=CRITIC_RESPONSE_SCHEMA,
            tool_calls=[{"tool": "validate_experiment", "result": tool_result}],
            validation_outcomes=tool_result,
        )
        if set(second) != {"decision"}:
            raise ValueError("Critic returned an invalid structured response.")
        if (
            not isinstance(second["decision"], str)
            or second["decision"] not in VALID_DECISIONS
        ):
            raise ValueError("Critic returned an unsupported decision.")
        effective_decision = (
            second["decision"] if validation_result.passed else "STOP"
        )
        selected_model = scientist_result.get("selected_model")
        selected_scores = (
            cv_results.get(selected_model)
            if isinstance(selected_model, str)
            else None
        )
        second["findings"] = [
            f"Deterministic validation checks: {dict(validation_result.checks)}.",
            f"Configured input feature names: {list(features)}.",
            "The audit checked the required baseline, candidate models, "
            "in-pipeline preprocessing, and six cross-validation metrics.",
        ]
        if selected_scores is not None and "f1_mean" in selected_scores:
            second["findings"].append(
                f"Selected candidate: {selected_model}; training-CV mean F1="
                f"{float(selected_scores['f1_mean']):.6f}."
            )
        else:
            second["findings"].append(
                "A valid model-selection result is not available."
            )
        second["risks"] = [
            "Titanic is public and the LLM may have prior knowledge of the data.",
            "Related passengers may cross a random row split; group isolation was "
            "not implemented.",
            "Training cross-validation results are not final hold-out metrics.",
        ]
        second["llm_decision"] = second["decision"]
        second["decision"] = effective_decision
        second["deterministic_validation"] = tool_result
        second["genuine_llm"] = self.backend.genuine
        second["provider"] = self.backend.provider
        return second, validation_result
