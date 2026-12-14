# Training-only EDA report

- Scope: `training_partition_only`
- Training rows: 712
- Duplicate training rows (features plus target): 72

## Feature profile

| Feature | Type | Missing | Missing fraction |
|---|---|---:|---:|
| pclass | numeric | 0 | 0.0000 |
| sex | categorical | 0 | 0.0000 |
| age | numeric | 137 | 0.1924 |
| sibsp | numeric | 0 | 0.0000 |
| parch | numeric | 0 | 0.0000 |
| fare | numeric | 0 | 0.0000 |
| embarked | categorical | 2 | 0.0028 |

## Training target counts

| Survival | Rows |
|---:|---:|
| 0 | 439 |
| 1 | 273 |

No hold-out rows or labels were used to produce this profile.
Duplicate passengers or related-family members can still cross a random row split; this limitation is documented in the project README.
