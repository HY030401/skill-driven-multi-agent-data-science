"""Manual entry point for the Titanic multi-agent experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from agents import backend_from_environment
from workflow import run_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("titanic",), default="titanic")
    arguments = parser.parse_args()
    project_root = Path(__file__).resolve().parent
    artifacts_root = project_root / "artifacts" / arguments.dataset
    backend = backend_from_environment()
    backend.verify_available()
    experiment_id, run_directory = run_experiment(
        backend=backend,
        project_root=project_root,
        artifacts_root=artifacts_root,
    )
    print(f"Experiment {experiment_id} artifacts: {run_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
