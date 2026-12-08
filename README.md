# Company Future Prediction

We use public data to study whether young French companies close within two years. We compare a model that predicts the two-year outcome directly with a model that works one year at a time. The second approach also predicts the financial values needed for the following year.

Here, closure means administrative closure in Sirene. It does not necessarily mean bankruptcy, and staying open does not necessarily mean a company is successful.

## Files

| File | What it does |
|---|---|
| [01_data_exploration.ipynb](01_data_exploration.ipynb) | First exploration of Sirene and financial statements, with an initial five-year closure experiment. |
| [02_direct_preprocessing.ipynb](02_direct_preprocessing.ipynb) | Prepares the data for a direct two-year closure prediction. Compares financial variables available in at least 30%, 50% or 70% of training accounts. |
| [03_recursive_preprocessing.ipynb](03_recursive_preprocessing.ipynb) | Prepares annual closure labels and pairs of consecutive balance sheets for the recursive approach. |
| [04_training_and_comparison.ipynb](04_training_and_comparison.ipynb) | Trains the annual financial models and closure classifiers, then compares direct and recursive predictions on the same evaluation data. |
| [recursive_utils.py](recursive_utils.py) | Functions shared by preprocessing and prediction, including the second annual step. |
| [tests/test_recursive.py](tests/test_recursive.py) | Checks that predictions are correctly reused and future labels do not enter the model inputs. |
| `data/` | Local datasets, prepared tables, trained models and results. Large files are not uploaded to GitHub. |

The notebooks show how the project developed: exploration first, then the direct approach, then the recursive approach. For the current comparison, run **03 followed by 04**, from the repository folder. Notebook 04 trains its own direct benchmark on matching evaluation data, so it does not require running 02 first.

## Data

Download the two Parquet files and place them in `data/`:

- [Sirene register](https://www.data.gouv.fr/datasets/base-sirene-des-entreprises-et-de-leurs-etablissements-siren-siret): `stock-stockunitelegale-parquet.parquet`.
- [Detailed financial statements](https://www.data.gouv.fr/datasets/donnees-financieres-detaillees-des-entreprises-format-parquet): `export-detail-bilan.parquet`.

The recursive notebooks keep the existing `part3_recursive_*` output filenames. Tests can be run with `python -m unittest discover -s tests`.

## What we found so far

On the current test set, the recursive model has a ROC-AUC of 0.731, compared with 0.719 for the direct model. Its F1 is slightly lower: 0.198 compared with 0.203. Keeping financial values unchanged works slightly better still, so predicting the next balance sheet has not yet shown an extra benefit.

The test set was already inspected during earlier experiments, so these results need confirmation on new data. The notebooks also explain the assumptions about closure dates, account availability and missing financial statements.
