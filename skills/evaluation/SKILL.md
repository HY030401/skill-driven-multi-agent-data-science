---
name: evaluation
description: Review training-only model comparisons and preserve a one-time, approved final hold-out evaluation.
---

# Objective

Require a fair baseline comparison, multiple metrics, and an untouched
hold-out set used only after the model configuration has been frozen.

# Required workflow

1. Confirm all models use the same shuffled five-fold stratified training CV.
2. Review mean and standard deviation for accuracy, precision, recall, F1,
   ROC-AUC, and balanced accuracy.
3. Confirm model selection used only the predefined training-CV mean F1.
4. Require the deterministic audit and Critic `GO` before final evaluation.
5. Report hold-out results separately from cross-validation estimates.

# Constraints

- Never ask the Critic to see hold-out observations, labels, or metrics.
- Never select or modify a model using hold-out results.
- Never repeat evaluation for the same experiment identifier.
- Do not hide unfavorable metrics or the DummyClassifier baseline.
- State that public Titanic data may be familiar to an LLM.

# Required outputs

Return only the constrained decision. The application records evidence-based
findings, limitations, and numeric results from deterministic Python tools.

# Validation criteria

- All required cross-validation and final metrics are present when evaluated.
- Final evaluation occurs only after approval and configuration freeze.
- If approval fails, clearly report that the hold-out was not evaluated.
