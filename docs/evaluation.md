# Evaluation

Code: `src/company_future/metrics.py`, used in `notebooks/04_training_and_comparison.ipynb`.

## Protocol

All choices (model, fill-rate variant, financial policy, decision threshold) are made on validation. The test set (11,545 rows, 563 closures within 24 months) is used once at the end. Both approaches are scored on exactly the same test rows.

## Metrics and why

- **PR-AUC (average precision), main metric.** Only 4.9% of rows close. PR-AUC measures how well the model ranks real closures at the top. A model that guesses at random scores the closure rate, 0.049.
- **Precision, recall and F1 at the chosen threshold**, with `binary_classif_perf` from the course. Precision is the share of alerts that are real closures; recall is the share of closures we catch.
- **ROC-AUC**, as a secondary check.
- Calibration curves, feature importance and permutation importance, on validation, to understand the models.

## Results on the test set

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Direct | 0.115 | 0.718 | 0.154 | 0.185 | 0.168 |
| Recursive | 0.123 | 0.731 | 0.136 | 0.366 | 0.198 |
| Recursive, finances unchanged | 0.125 | 0.732 | 0.140 | 0.377 | 0.204 |
| Random guess (closure rate) | 0.049 | 0.500 | – | – | – |

## What the results mean

- **Both approaches beat random guessing by about 2.5×** on PR-AUC.
- **In real use**, the recursive model at its chosen threshold catches **about 37% of the companies that will close**, and **about 1 alert in 7 is a real closure**: almost 3 times better than picking companies at random (1 in 20).
- **Recursive vs direct:** the recursive model is slightly higher (+0.009 PR-AUC on average), but a bootstrap over test companies (500 resamples) gives a 95% interval from −0.003 to +0.022. The interval contains 0, so **the two approaches are not significantly different**.
- **Predicting next year's finances does not help yet:** keeping the balance sheet unchanged for year 2 scores as well as predicting it.
- **Most useful variables** (permutation importance): company age first, then size-related balance-sheet values (`EE`, `log_EE`) and the ratio `EC/EE`. This shows what the model uses, not a cause of closure.
- **The default threshold of 0.5 is useless here:** the yearly model gives no company a risk above 50%, so it would flag nobody. Choosing the threshold on validation is necessary.

## Limits

- Only companies publishing full public accounts are covered: about 13% of the sampled companies.
- Closure in Sirene is not the same as bankruptcy.
- The 6-month filing delay and the Sirene snapshot date are assumptions.
- The test set was already looked at during earlier versions of the project, so these results should be confirmed on new data.

## Conclusion

Working year by year is not worse than predicting two years at once, but with this data it is not clearly better. With few closures and few companies publishing accounts, the yearly models cannot gain much from predicted finances. More companies, or more information such as establishments and simplified accounts, would be the next step.