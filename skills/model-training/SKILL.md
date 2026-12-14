---
name: model-training
description: Select among fixed, leakage-safe Titanic classifiers using training-only stratified cross-validation F1.
---

# Objective

Recommend the best eligible candidate using the reported training-only
cross-validation results, without adjusting experiments against hold-out data.

# Required workflow

1. Review the Analyst's structured findings and the supplied candidate scores.
2. Compare the DummyClassifier baseline, LogisticRegression, and
   RandomForestClassifier results.
3. Choose between the two candidate classifiers using the highest mean
   five-fold training CV F1; ties use the first candidate in the documented
   deterministic ordering.
4. Request the `select_best_by_f1` validation tool.
5. Return the candidate name and an evidence-based rationale.

# Constraints

- Do not tune hyperparameters, thresholds, features, or random seeds.
- Do not override the predefined F1 selection metric.
- Do not claim CV performance is final hold-out performance.
- Never request or use hold-out rows, labels, or metrics.
- Never fabricate numerical results.

# Required outputs

Return `recommended_model` and `tool_requests`. The application records the
selection rationale from the deterministic CV result instead of accepting
free-text metric claims.

# Validation criteria

- Recommendation is one of the allow-listed model names.
- Recommendation equals the deterministic training-CV F1 winner.
- The tool result and any single correction round are recorded.
