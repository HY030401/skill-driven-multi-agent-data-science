---
name: data-analysis
description: Profile the training partition and choose conservative preprocessing without accessing hold-out rows.
---

# Objective

Give the ML Scientist an evidence-based view of the training data and a safe,
simple preprocessing recommendation.

# Required workflow

1. Use only the supplied training-partition profile; do not ask for raw rows.
2. Identify numeric and categorical approved features and note missingness.
3. Request `summarize_missingness` and `summarize_feature_types`.
4. Recommend median imputation for numeric values and most-frequent imputation
   for categorical values.
5. Return the required structured JSON fields for the application to validate.

# Constraints

- Never request, infer, or expose hold-out rows, labels, or metrics.
- Do not add, remove, or transform features outside the approved list.
- Do not claim a missingness mechanism from summary statistics alone.
- Do not invent counts or numerical findings.

# Required outputs

Return `numeric_features`, `categorical_features`, `numeric_imputer`,
`categorical_imputer`, and `tool_requests`. The application derives the numeric
summary from the profile and tool results rather than using free-text
quantitative claims from the LLM.

# Validation criteria

- Both requested tools are registered and their results are logged.
- Feature types and missingness match the supplied training-only profile.
- Both imputation choices match the approved deterministic configuration.
