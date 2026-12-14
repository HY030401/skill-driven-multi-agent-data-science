"""Dataset acquisition, stratified splitting, and training-only profiling."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
from sklearn.model_selection import train_test_split

from validation import APPROVED_FEATURES, TARGET, ValidationError, validate_features


DATASET_REPOSITORY_COMMIT = "71e2436a092d714350de0fc409ca8a8714e7e78f"
DATASET_URL = (
    "https://raw.githubusercontent.com/mwaskom/seaborn-data/"
    f"{DATASET_REPOSITORY_COMMIT}/titanic.csv"
)
EXPECTED_DATASET_SHA256 = "81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2"
DATASET_VERSION = f"seaborn-data@{DATASET_REPOSITORY_COMMIT}/titanic.csv"
DEFAULT_FEATURES = APPROVED_FEATURES


@dataclass(frozen=True)
class DataSplit:
    X_train: pd.DataFrame
    X_holdout: pd.DataFrame
    y_train: pd.Series
    y_holdout: pd.Series
    train_ids: tuple[Any, ...]
    holdout_ids: tuple[Any, ...]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_titanic(path: Path) -> tuple[pd.DataFrame, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        request = urllib.request.Request(
            DATASET_URL, headers={"User-Agent": "skill-driven-ds-assignment/1.0"}
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = response.read()
        except (OSError, TimeoutError) as error:
            raise RuntimeError(
                f"Unable to download Titanic data from {DATASET_URL}: {error}"
            ) from error
        path.write_bytes(body)

    checksum = sha256_file(path)
    if EXPECTED_DATASET_SHA256 != "TO_BE_PINNED" and checksum != EXPECTED_DATASET_SHA256:
        raise ValueError(
            "Titanic dataset checksum does not match the pinned source version: "
            f"expected {EXPECTED_DATASET_SHA256}, got {checksum}."
        )
    frame = pd.read_csv(path)
    required = set(DEFAULT_FEATURES).union({TARGET})
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError("Titanic dataset is missing required columns: " + ", ".join(missing))
    if frame[TARGET].isna().any():
        raise ValueError("Titanic target contains missing labels.")
    if not set(frame[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Titanic survival target must contain binary 0/1 labels.")
    validate_features(DEFAULT_FEATURES, TARGET)
    return frame, checksum


def stratified_split(
    frame: pd.DataFrame,
    *,
    features: tuple[str, ...] = DEFAULT_FEATURES,
    target: str = TARGET,
) -> DataSplit:
    validate_features(features, target)
    missing = set(features).union({target}).difference(frame.columns)
    if missing:
        raise ValueError("Missing selected dataset columns: " + ", ".join(sorted(missing)))
    row_ids = pd.Series(frame.index.to_numpy(), index=frame.index, name="row_id")
    train_ids, holdout_ids = train_test_split(
        row_ids,
        test_size=0.20,
        random_state=42,
        stratify=frame[target],
    )
    X = frame.loc[:, list(features)]
    y = frame.loc[:, target]
    return DataSplit(
        X_train=X.loc[train_ids.index].copy(),
        X_holdout=X.loc[holdout_ids.index].copy(),
        y_train=y.loc[train_ids.index].copy(),
        y_holdout=y.loc[holdout_ids.index].copy(),
        train_ids=tuple(train_ids.tolist()),
        holdout_ids=tuple(holdout_ids.tolist()),
    )


def profile_training_data(
    X_train: pd.DataFrame, y_train: pd.Series
) -> dict[str, Any]:
    if not X_train.index.equals(y_train.index):
        raise ValueError("Training features and labels must have matching row indexes.")
    numeric = X_train.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in X_train.columns if column not in numeric]
    missing = {
        column: {
            "count": int(X_train[column].isna().sum()),
            "fraction": float(X_train[column].isna().mean()),
        }
        for column in X_train.columns
    }
    numeric_summary: dict[str, Mapping[str, float | None]] = {}
    for column in numeric:
        values = X_train[column].describe()
        numeric_summary[column] = {
            key: (None if pd.isna(values[key]) else float(values[key]))
            for key in ("mean", "std", "min", "25%", "50%", "75%", "max")
        }
    categorical_summary = {
        column: {
            "unique_count": int(X_train[column].nunique(dropna=True)),
            "top_values": {
                str(key): int(value)
                for key, value in X_train[column].value_counts(dropna=False).head(8).items()
            },
        }
        for column in categorical
    }
    duplicate_count = int(
        pd.concat([X_train, y_train.rename(TARGET)], axis=1).duplicated().sum()
    )
    return {
        "data_scope": "training_partition_only",
        "rows": int(len(X_train)),
        "feature_columns": list(X_train.columns),
        "feature_types": {
            column: ("numeric" if column in numeric else "categorical")
            for column in X_train.columns
        },
        "missing_values": missing,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "target_distribution": {
            str(key): int(value) for key, value in y_train.value_counts().sort_index().items()
        },
        "duplicate_training_rows": duplicate_count,
    }


def execute_eda_tool(tool_name: str, profile: Mapping[str, Any]) -> dict[str, Any]:
    if profile.get("data_scope") != "training_partition_only":
        raise ValidationError("EDA tools accept training-partition profiles only.")
    if tool_name == "summarize_missingness":
        return {"missing_values": profile["missing_values"]}
    if tool_name == "summarize_feature_types":
        return {
            "feature_types": profile["feature_types"],
            "numeric_summary": profile["numeric_summary"],
            "categorical_summary": profile["categorical_summary"],
        }
    raise PermissionError(f"EDA tool {tool_name!r} is not available.")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
