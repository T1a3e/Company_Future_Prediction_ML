# Company_Future_Prediction_ML
The objective of this project is to use open data (found in annuaires-entreprises.data.gouv.fr) to predict if a compagny will succeed or go bankrupt in its early stages. This will allow us to know the decinding criterias that make a start up successful and use this in our future carreer to maybe launch a start up someday.

## Data Sources

This project uses public open datasets published by the French government:

- **Detailed Financial Statements (`export-detail-bilan.parquet`):** [Données financières détaillées des entreprises (format parquet)](https://www.data.gouv.fr/datasets/donnees-financieres-detaillees-des-entreprises-format-parquet) on `data.gouv.fr` (Licence Ouverte / Open Licence 2.0). choose the parquet file of (2.6 GB)
- **SIRENE Register:** [Base Sirene des entreprises et de leurs établissements](https://www.data.gouv.fr/datasets/base-sirene-des-entreprises-et-de-leurs-etablissements-siren-siret) on `data.gouv.fr`. choose the parquet file of (685 MB)


> **Note:** Raw `.parquet` / `.zip` / `.csv` data files are not committed to this repository due to file size; download them from the links above and place them in your local data directory before running the notebooks.

## Experiments and execution order

- `datapreprocesing.ipynb`: initial data exploration and first five-year closure experiment.
- `ubdateddatapreprocesing.ipynb`: direct 24-month closure preparation, including 30/50/70% financial-code variants.
- `part3_preprocessing.ipynb` then `part3_training.ipynb`: the group's step-by-step approach extended to annual financial prediction and recursive closure prediction. Run both from the repository folder. `part3_utils.py` shares the same feature transformations between observed and predicted states.

Part 3 retains the original cohort filters, account extraction, ratio/log transformations, inspection and train/validation/test workflow. It now starts from a balance sheet assumed available six months after fiscal closing, predicts next-year financial values and applies the same annual closure classifier twice. Missing future accounts do not remove classification examples. It also refits a direct 24-month benchmark on **identical evaluation rows**, so the comparison is meaningful; its scores are not interchangeable with scores from a different split in the direct notebook.

Part 3 uses the course's trees/forests, training-only median filling and three fill-rate variants. Its default sample is 500,000 companies; strict firm and calendar splits discard many rows, so smaller samples may contain too few closures. Annual training uses all training-company rows with a one-year outcome before validation (9,025 rows, 196 closures in the saved run); the direct model requires a two-year outcome (2,336 rows). Evaluation rows are identical. Derived data, model pickles and result CSVs stay local under `data/part3_recursive_*`; the older exports are not overwritten.

Financial transitions compare predicted levels, predicted changes and persistence per code using validation RMSE. The recursive validation grid also checks missing-value preservation and smaller predicted changes. Read the assumptions in the notebooks: current Sirene closure dates are proxies, the snapshot coverage date and six-month filing delay are assumptions, and administrative closure is neither bankruptcy nor a complete measure of success. The test split was inspected during the initial experiment: subsequent results are exploratory reuse, not a new independent confirmation. Settings are selected on validation, not on the new test scores.

Run the recursive transformation checks with `python -m unittest discover -s tests`. Notebook outputs contain the executed comparison; models and full result tables can be rebuilt locally.

### Current exploratory comparison

On the same 11,545 test observations (563 closures), using validation-selected configurations and thresholds:

| Method | Average precision | ROC-AUC | F1 |
|---|---:|---:|---:|
| Direct 24-month classifier | 0.1150 | 0.7193 | 0.2031 |
| Annual chain with predicted finances | 0.1229 | 0.7311 | 0.1983 |
| Annual chain with unchanged finances | 0.1254 | 0.7317 | 0.2037 |

The improved recursive model ranks risk better than the direct benchmark on this reused test split, but its F1 is slightly lower. Keeping financial values unchanged performs slightly better still: predicting financial evolution has not demonstrated additional value here. The selected recursive scenario uses the 70% fill-rate variant, a regularized forest, per-code transition selection, preserved missingness and half-sized financial changes. These small differences are descriptive, not evidence of statistical significance or of superiority on new data.
