# Titanic experiment report

- Experiment: `20261214T040905Z-0a38e793`
- Dataset version: `seaborn-data@71e2436a092d714350de0fc409ca8a8714e7e78f/titanic.csv`
- Critic decision: **GO**
- Model selection metric: 5-fold training-only mean F1

## Training-only cross-validation

| Model | F1 mean | F1 std | Accuracy mean | Precision mean | Recall mean | ROC-AUC mean | Balanced accuracy mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| dummy_baseline | 0.0000 | 0.0000 | 0.6166 | 0.0000 | 0.0000 | 0.5000 | 0.5000 |
| logistic_regression | 0.7260 | 0.0341 | 0.7963 | 0.7531 | 0.7034 | 0.8551 | 0.7788 |
| random_forest | 0.7329 | 0.0413 | 0.8160 | 0.8220 | 0.6628 | 0.8693 | 0.7870 |

## Final hold-out evaluation

Selected model: `random_forest`.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| random_forest | 0.8156 | 0.8750 | 0.6087 | 0.7179 | 0.8435 | 0.7771 |
| dummy_baseline | 0.6145 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.5000 |

Agents received training-only profiles and CV results; no hold-out rows, labels, or evaluation metrics entered agent context.
Titanic is public and may be familiar to LLMs. These safeguards address the implemented workflow, not every possible form of reward hacking.
