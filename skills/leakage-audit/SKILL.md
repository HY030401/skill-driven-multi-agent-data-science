---
name: leakage-audit
description: Audit approved features, stratified split isolation, and in-pipeline preprocessing before model approval.
---

# Objective

Challenge the experiment for target leakage, outcome-derived features, split
overlap, and preprocessing fitted outside cross-validation pipelines.

# Required workflow

1. Review only feature names, training-only profiles, model configurations,
   cross-validation summaries, and deterministic audit output.
2. Request `validate_experiment` and distinguish its checks from judgment.
3. Inspect the approved input feature list and target separation.
4. Confirm the baseline and both candidate models are present.
5. Return a supported `GO`, `FIX_FIRST`, or `STOP` decision.

# Constraints

- Do not ask for or access hold-out rows, labels, or results.
- Do not override a failed deterministic check.
- Do not call a random row split protection against related-passenger leakage.
- Do not assert the workflow prevents every possible leakage mechanism.
- Do not invent evidence.

# Required outputs

Return only `decision` as a constrained JSON object after the audit tool has
returned. The application assembles findings and risks from deterministic
validation evidence and documented limitations.

# Validation criteria

- Deterministic validation passed before the final hold-out stage.
- The Critic decision is supported by concrete configuration and result evidence.
- The application blocks final evaluation unless both deterministic validation
  and Critic approval pass.
