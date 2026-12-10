# Training

Code: `src/company_future/split.py` and `src/company_future/train.py`, used in `notebooks/04_training_and_comparison.ipynb`.

## Train / validation / test split

Two rules prevent leakage:

1. **Different companies.** Companies are split 60% / 20% / 20% (seed 42), so no company appears in two sets.
2. **Separate periods.** Each set has its own dates:
   - train: the whole 24-month outcome ends before 2020;
   - validation: landmarks from 2020, outcomes ending before 2023;
   - test: landmarks from 2023, outcomes known by the Sirene snapshot.

The training outcomes are fully known before validation starts, like in real use.

| Set | Rows | Closures within 24 months |
|---|---|---|
| Train (direct) | 2,336 | 124 |
| Train (yearly model) | 9,025 | 196 closures within 12 months |
| Validation | 4,926 | 242 |
| Test | 11,545 | 563 |

The yearly model needs only 12 months of follow-up, so it can use more training rows. Both approaches are evaluated on exactly the same validation and test rows.

## Measuring quality

The main metric is **PR-AUC** (average precision): how well the model puts the companies that really close at the top of its ranking. With about 5% of closures, accuracy would be misleading: predicting "nobody closes" gives 95% accuracy. See [evaluation.md](evaluation.md).

## Candidate models

Closure classifiers (random forests use 100 trees, `max_features=0.7`, seed 42):

| Name | Model | Depth | Min. samples per leaf |
|---|---|---|---|
| `tree` | decision tree | 5 | 15 |
| `forest_regularized` | random forest | 5 | 30 |
| `forest_small` | random forest | 8 | 10 |
| `forest_deeper` | random forest | 16 | 5 |

Each is tried on the 3 fill-rate variants, for both approaches.

**Financial forests (recursive only).** For each balance-sheet field, validation RMSE chooses between a forest predicting next year's value, a forest predicting the change, and simply keeping the current value. With fewer than 20 validation targets, we keep the current value.

The recursive approach also tries four ways of using the predicted balance sheet: predicted values everywhere, the best method per field, keeping the original missing values, and only half of each predicted change.

## How the final models are chosen

For each approach, the candidate with the **highest validation PR-AUC** is kept. The decision threshold is then chosen on validation as the one with the best F1. The test set is only used once all choices are fixed.

| Approach | Model | Variant | Validation PR-AUC | Decision |
|---|---|---|---|---|
| Direct | `forest_deeper` | 70% | 0.129 | **kept** |
| Direct | `forest_small` | 30% | 0.123 | dropped (−0.006) |
| Direct | `forest_regularized` | 30% | 0.118 | dropped (−0.011) |
| Direct | `tree` | 70% | 0.083 | dropped (−0.045) |
| Recursive | `forest_regularized`, half changes | 70% | 0.126 | **kept** |
| Recursive | `forest_small` | 50% | 0.117 | dropped (−0.009) |
| Recursive | `forest_deeper` | 70% | 0.116 | dropped (−0.009) |
| Recursive | `tree` | 30% | 0.096 | dropped (−0.029) |

**Why the others were dropped:** the single decision tree is clearly worse for both approaches, because averaging many trees gives more stable predictions. The forest settings are close to each other, so the choice between them matters less.

**Overfitting check:** the deeper direct forest reaches PR-AUC 0.97 on its training data but 0.13 on validation, so it memorises the training companies. It still has the best validation score, which is what we select on. The recursive forest is more regularised (0.18 on train vs 0.13 on validation).