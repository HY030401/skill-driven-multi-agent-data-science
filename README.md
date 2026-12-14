# Skill-Driven Multi-Agent Data Science System

A compact, reproducible Titanic classification assignment demonstrating three
LLM agents that use runtime-loaded `SKILL.md` instructions alongside
deterministic Python data science tools. The workflow favors an honest
evaluation over a performance target.

## Video Demonstration

**YouTube:** Coming soon.

The presentation will explain the multi-agent architecture, `SKILL.md`
integration, completed Titanic experiment, anti-reward-hacking safeguards, and
experimental results.

## Assignment requirements addressed

- Three distinct, structured LLM agents: Data Analyst, ML Scientist, and Critic.
- Four runtime-loaded skills: data analysis, model training, leakage audit, and
  evaluation.
- Deterministic stratified 80/20 split (`random_state=42`), training-only EDA,
  in-pipeline preprocessing, five-fold stratified cross-validation, baseline,
  multiple metrics, and gated final hold-out evaluation.
- Tests that exercise actual feature, split, pipeline, tool access, baseline,
  metric, approval, and one-shot hold-out enforcement.

## Architecture

```text
Pinned public Titanic CSV
          |
Deterministic stratified 80/20 split
          |
Training-only profile and EDA
          |
Data Analyst + skills/data-analysis/SKILL.md
          |  approved EDA tool calls and structured findings
ML Scientist + skills/model-training/SKILL.md
          |  fixed model comparison and training-CV F1 selection
Critic + skills/leakage-audit and skills/evaluation
          |  deterministic audit tool, then GO / FIX_FIRST / STOP
          |
Frozen configuration -> one gated final hold-out evaluation
          |
Unique run artifacts, metrics, plots, and event log
```

The application exposes only four narrowly scoped tool names to agents:
training-profile summaries, deterministic CV-F1 selection, and deterministic
experiment validation. They cannot read files, run shell or Python, browse the
internet, or invoke the final evaluator. Agent payloads are checked for
hold-out/test fields. The final evaluator is separate from the agent tool
registry and refuses evaluation without deterministic validation, Critic GO,
and a genuine (non-mock) backend. These are application-level controls, not a
production security sandbox.

All three agents use one backend. The default is an already-installed local
Ollama model through its HTTP API. The optional OpenAI-compatible backend is
disabled by default and makes no requests unless explicitly configured.
Responses are constrained JSON, generation is bounded, timeouts are finite,
and there are no automatic retries. One model-selection correction is allowed.
Agent logs include the backend, loaded skill file paths and SHA-256 hashes,
structured decisions, actual tools, and validation outcomes. Mock responses
are used only in offline tests and are marked `genuine_llm: false`.

The AI Data Science Team repository was inspected, but its package requires a
large LangChain/LangGraph/app dependency surface and its sample ML integrations
include H2O/MLflow; those components are unnecessary here. The project adapts
the agent-plus-deterministic-tool pattern with a small standard-library HTTP
client instead. Relevant EDA, classification, and data-wrangling skill ideas
informed the four purpose-written assignment skills. The original agent
implementations and skill text were not copied; see [REFERENCES.md](REFERENCES.md).

## Data and features

The dataset is the labeled Titanic CSV from the `seaborn-data` repository at
commit `71e2436a092d714350de0fc409ca8a8714e7e78f`. It is downloaded on first
execution to `data/titanic.csv`; its SHA-256 is
`81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2` and is
checked against the pinned value in `data_tools.py` and recorded in run artifacts.
The unlabeled Kaggle test data is not used.

The target is `survived`. The approved inputs are `pclass`, `sex`, `age`,
`sibsp`, `parch`, `fare`, and `embarked`. Identifiers and outcome-derived fields
such as `alive`, `boat`, and `body` are excluded; only the fixed approved
feature allow-list can enter the model.

The hold-out is separated before any EDA or preprocessing. EDA uses training
rows only. `ColumnTransformer` and `Pipeline` place median numeric imputation,
categorical mode imputation, one-hot encoding, and (for logistic regression)
numeric scaling inside each CV fold. The models are a most-frequent
`DummyClassifier`, `LogisticRegression`, and a small fixed
`RandomForestClassifier`. All use the same shuffled five-fold `StratifiedKFold`
with seed 42. The final candidate is selected by training-CV mean F1 only.

Reported metrics are accuracy, precision, recall, F1, ROC-AUC, and balanced
accuracy. CV means and standard deviations are kept distinct from final
hold-out metrics. A persistent ledger prevents final evaluation of the same
dataset/split across experiment IDs or command reruns. No retry or parameter
adjustment is done after evaluation.

## Setup and execution (Windows PowerShell)

Python 3.11 is recommended. From this directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start an Ollama service and select a model that is already installed. No model
is downloaded automatically:

```powershell
$env:LLM_BACKEND = "ollama"
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
$env:OLLAMA_MODEL = "qwen3:4b"
.\.venv\Scripts\python.exe main.py --dataset titanic
```

The application first checks the local Ollama endpoint and requested model.
The original run used an Ollama backend and is documented as using
`qwen3:4b`. The exact model tag was not preserved in the original run
configuration or execution log, so it cannot be independently verified from
those artifacts.
If Ollama is unavailable, the run stops before downloading data or evaluating
the hold-out. The optional OpenAI backend requires explicit environment
configuration (`LLM_BACKEND=openai`, `OPENAI_API_KEY`, and `OPENAI_MODEL`).
It can incur charges; do not configure it without authorization.

This repository includes the completed experiment artifacts. The persistent
ledger prevents another final evaluation of the same dataset and split.
Running `main.py` may invoke the agents, but the ledger will block a repeated
final evaluation of this completed split. Inspect the saved results and run
the offline tests below without rerunning the final evaluation.

Run offline tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The offline suite completed **13 tests passed** using synthetic data and
explicit mock LLM responses; these tests do not run the genuine Titanic
hold-out evaluation. Separately, the genuine three-agent Ollama run completed,
the Critic returned `GO`, and all deterministic validation checks passed. No
paid API was used.

## Results and run artifacts

Genuine end-to-end experiment: `20261214T040905Z-0a38e793`. The stratified split
used 712 training rows and isolated 179 hold-out rows. Agents received
training-only profiles and CV results; the hold-out evaluator ran once after
the configuration was frozen and Critic approved. The selected model was
Random Forest, chosen by training-CV mean F1.

### Five-fold training-only cross-validation (mean ± population standard deviation)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Dummy baseline | 0.6166 ± 0.0027 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 |
| Logistic regression | 0.7963 ± 0.0278 | 0.7531 ± 0.0499 | 0.7034 ± 0.0413 | 0.7260 ± 0.0341 | 0.8551 ± 0.0214 | 0.7788 ± 0.0274 |
| Random forest | 0.8160 ± 0.0233 | 0.8220 ± 0.0240 | 0.6628 ± 0.0581 | 0.7329 ± 0.0413 | 0.8693 ± 0.0196 | 0.7870 ± 0.0299 |

### One-time final hold-out evaluation

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Random forest | 0.8156 | 0.8750 | 0.6087 | 0.7179 | 0.8435 | 0.7771 |
| Dummy baseline | 0.6145 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.5000 |

The run directory
[`artifacts/titanic/20261214T040905Z-0a38e793/`](artifacts/titanic/20261214T040905Z-0a38e793/)
contains:

- `experiment_config.json`, `split_manifest.json`, `data_profile.json`,
  `eda_report.md`
- `cv_results.csv`, `critic_report.json`, `agent_log.jsonl`
- `final_metrics.json`, `confusion_matrix.png`, `roc_curve.png`,
  `model_comparison.png`, `eda_missingness.png`, `final_report.md`

The log records each agent, loaded skill hashes, structured choices, tool calls,
and deterministic checks. If Critic approval or deterministic validation
fails, the hold-out is not evaluated and the report says why. Completed run
directories are never overwritten. The shared
`artifacts/titanic/holdout_evaluation_ledger.json` records claimed/completed
dataset and split fingerprints without storing row identifiers.

## Limitations

- Titanic is public, and LLMs may have prior knowledge of its common patterns.
- A random passenger-row split can place related passengers in both partitions;
  this project reports duplicate rows but does not implement group-aware
  splitting because the selected safe feature set omits passenger/family IDs.
- Dataset characteristics and scores are not evidence of deployment utility.
- Tool restrictions are application-level controls, not a complete security
  boundary. They address the specified workflow checks, not all forms of
  leakage or reward hacking.
- This project has no standalone license selected; see
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for incorporated notices.

## Project structure

```text
agents.py             Constrained Ollama/OpenAI-compatible agent calls
data_tools.py         Pinned Titanic download, split, training-only EDA
model_tools.py        Pipelines, CV, metrics, one-shot hold-out evaluator
validation.py         Leakage, access, metrics, approval, and hold-out ledger
workflow.py           Multi-agent orchestration and artifact generation
main.py               Manual command-line entry point
skills/               Four runtime-loaded SKILL.md instruction files
tests/                Synthetic-data and mocked-agent tests
artifacts/titanic/    Unique genuine run outputs
REFERENCES.md         Source revisions, license review, adaptation notes
VIDEO_OUTLINE.md      5–8 minute presentation outline
```

## Submission

The repository includes the implementation, references, tests, and completed
experiment artifacts. The presentation remains to be recorded; use
[VIDEO_OUTLINE.md](VIDEO_OUTLINE.md) and replace the YouTube placeholder above
with the published video link.
