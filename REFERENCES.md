# References and reuse record

The three repositories below were inspected locally. The recorded commit IDs
are the revisions inspected for this assignment.

| Repository | Source URL | Inspected commit | License observed |
|---|---|---|---|
| AI Data Science Team | https://github.com/business-science/ai-data-science-team | `4ffeb7f38178aa250917f29b01355f8b89ba809e` | MIT; `LICENSE` |
| Data Science Agent Skills | https://github.com/Emily2040/data-science-agent-skills | `f6a146581a847c3cde648aff0b7e6a399834e47a` | No `LICENSE`, `COPYING`, or `NOTICE` file found at repository root |
| Data Scientist Skills | https://github.com/ericwang915/data-scientist-skills | `c8bfca72a6bdc1300a52963e59b420214cdefe19` | MIT; `LICENSE` |

## Components and adaptations

- **AI Data Science Team:** inspected `README.md`, `LICENSE`, package layout,
  requirements, `ai_data_science_team/multiagents/pandas_data_analyst.py`,
  `ai_data_science_team/multiagents/supervisor_ds_team.py`, the
  `examples/multiagents/pandas_data_analyst.ipynb` example, and orchestration.
  Its LLM-agent and
  deterministic-tool pattern informed `agents.py` and `workflow.py`; no source
  files were copied. The package was not installed because its baseline
  dependency manifest pulls in LangChain, LangGraph, Streamlit, database,
  plotting, and other packages that are unnecessary for this small local
  workflow. A standard-library HTTP client is the simpler fallback.
- **Data Science Agent Skills:** inspected the leakage-adversary,
  baseline-ablation, metric-review, evaluation-reality, and provenance skill
  guidance. Those ideas informed the independent validation, honest metric
  reporting, and event logging. No files or wording were copied or redistributed
  because the repository had no license notice in the inspected checkout.
- **Data Scientist Skills:** inspected the MIT-licensed EDA profile,
  classification, and missing-data skills. Their general workflow concepts
  informed the new training-profile and pipeline skills. The assignment's four
  `SKILL.md` files were written independently and adapted to the constraints
  here; no original skill text was copied.
- **Titanic data:** downloaded only from the public `seaborn-data` repository
  at commit `71e2436a092d714350de0fc409ca8a8714e7e78f`; checksum and source are
  recorded in each genuine experiment's configuration. The CSV is excluded
  from Git by `.gitignore`.

No reference repository is a runtime dependency. The complete reference
checkouts are not copied into the submission. MIT notices are included in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
