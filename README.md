# Company Future Prediction

We use public data to study whether young French companies close within two years. We compare a model that predicts the two-year outcome directly with a model that works one year at a time. The second approach also predicts the financial values needed for the following year.

Here, closure means administrative closure in Sirene. It does not necessarily mean bankruptcy, and staying open does not necessarily mean a company is successful.

The financial comparison covers companies with usable public type-C accounts. Many businesses do not publish these accounts and are therefore absent. Our results describe the companies that file, not all young French firms. A company with an initial account but no next-year account still stays in the closure data; only its missing financial targets are excluded from regression.

## Files

| File | What it does |
|---|---|
| [notebooks/01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) | First exploration of Sirene and financial statements, with an initial five-year closure experiment. |
| [notebooks/02_direct_preprocessing.ipynb](notebooks/02_direct_preprocessing.ipynb) | Prepares the data for a direct two-year closure prediction. Compares financial variables available in at least 30%, 50% or 70% of training accounts. |
| [notebooks/03_recursive_preprocessing.ipynb](notebooks/03_recursive_preprocessing.ipynb) | Prepares annual closure labels and pairs of consecutive balance sheets for the recursive approach. |
| [notebooks/04_training_and_comparison.ipynb](notebooks/04_training_and_comparison.ipynb) | Trains the annual financial models and closure classifiers, then compares direct and recursive predictions on the same evaluation data. |
| [src/company_future/preprocess.py](src/company_future/preprocess.py) | Builds the model inputs and fills missing values with training medians. |
| [src/company_future/split.py](src/company_future/split.py) | Splits companies into train, validation and test with strict date windows. |
| [src/company_future/train.py](src/company_future/train.py) | Candidate models and the recursive (year-by-year) prediction. |
| [src/company_future/metrics.py](src/company_future/metrics.py) | Decision threshold choice and the scores used to compare models. |
| [src/company_future/app.py](src/company_future/app.py) | Demo app: pick a company and compare its predicted closure risk with what happened. |
| `data/` | Local datasets, prepared tables, trained models and results. Large files are not uploaded to GitHub; only the test predictions used by the demo app are included. |
| [tests/test_recursive.py](tests/test_recursive.py) | Checks that predictions are correctly reused and future labels do not enter the model inputs. |

The notebooks show how the project developed: exploration first, then the direct approach, then the recursive approach. For the current comparison, run **03 followed by 04**, from the `notebooks/` folder. Notebook 04 trains its own direct benchmark on matching evaluation data, so it does not require running 02 first.

## Data

Download the two Parquet files and place them in `data/`:

- [Sirene register](https://www.data.gouv.fr/datasets/base-sirene-des-entreprises-et-de-leurs-etablissements-siren-siret): `stock-stockunitelegale-parquet.parquet`.
- [Detailed financial statements](https://www.data.gouv.fr/datasets/donnees-financieres-detaillees-des-entreprises-format-parquet): `export-detail-bilan.parquet`.

The recursive notebooks keep the existing `part3_recursive_*` output filenames. Tests can be run with `uv run python -m unittest discover -s tests`.

## Installation

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). From the project folder:

```
uv sync
```

This creates `.venv/` with Python 3.12 and every dependency, including the course package `eclyon`. In VS Code, select the kernel **company-future (.venv)** for the notebooks.

## How to use it

- **Notebooks:** run `notebooks/03_recursive_preprocessing.ipynb`, then `notebooks/04_training_and_comparison.ipynb`.
- **Tests:** `uv run python -m unittest discover -s tests`
- **Demo app:** `uv run python -m company_future.app`, then open the link it prints (usually http://127.0.0.1:7860). The app reads the test predictions in `data/` (included in the repository) and the Sirene file for company names, so download the Sirene file first.

## Documentation

The choices behind the project are explained in [docs/](docs/): [overview](docs/overview.md), [preprocessing](docs/preprocessing.md), [training](docs/training.md) and [evaluation](docs/evaluation.md).

## Contributors

- Ilian Gouliardon
- Tiago Ballesteros
- Ilija Tacevic

## Methods from the course

- Chapter 2: `eclyon.transforms.process_df`, with training medians reused for later data.
- Chapter 3: random-forest regression for next-year financial values.
- Chapter 4: decision trees and random forests for closure, `binary_classif_perf`, and `CalibrationDisplay` on validation.
- Chapter 5: `rf_feat_importance` and validation `permutation_importance`.
The `eclyon` course package is installed automatically by `uv sync`. No chapter-6 model is used. Matching annual accounts and chaining the models are our project-specific experiment, built from the regression and classification methods above. Calibration plots are checks, not a claim that the probabilities have been recalibrated.

## What we found so far

On the current test set, the recursive model reaches a PR-AUC (average precision) of 0.123, compared with 0.115 for the direct model. A model that guesses at random scores about 0.049, the share of companies that close, so both models are about 2.5 times better than random. ROC-AUC tells the same story: 0.731 for the recursive model and 0.718 for the direct one. Keeping financial values unchanged works about as well (PR-AUC 0.125), so predicting the next balance sheet has not yet shown an extra benefit.

## Bootstrap result

A bootstrap over test companies gives a PR-AUC difference of +0.009 (95% interval −0.003 to +0.022), so the two approaches are not significantly different.

The test set was already inspected during earlier experiments, so these results need confirmation on new data. The notebooks also explain the assumptions about closure dates, account availability and missing financial statements.

