# Preprocessing

Code: `src/company_future/preprocess.py` and `src/company_future/split.py`, used in `notebooks/03_recursive_preprocessing.ipynb`.

## 1. Selecting companies

From Sirene we keep companies that:

- were created between 2016 and 2020 (young companies, with enough years of follow-up);
- are not hidden (`statutDiffusionUniteLegale != "P"`) or purged;
- are not sole proprietors (`categorieJuridiqueUniteLegale != 1000`), which almost never publish accounts;
- have a consistent closure date (not before creation, not after the snapshot).

We take a random sample of **500,000 companies** (seed 42) so the pipeline runs on a laptop.

## 2. Extracting balance sheets

We keep full balance sheets (`type_bilan = 'C'`) published between creation and the end of 2025. Each `liasse` field becomes a column. The values `2147483647` and `-2147483648` are placeholders for "no value", so they become missing. This gives **202,979 balance sheets from 64,580 companies**.

## 3. One row per balance sheet, with a filing delay

Each row starts from a real balance sheet. Accounts are not public immediately, so we assume they are **known 6 months after the financial year ends**. This date is the *landmark*: the moment we make a prediction. Using the accounts earlier would leak information the model could not have in real life.

We remove rows where the company had already closed at the landmark (624) and rows without 24 months of follow-up before the Sirene snapshot (25,666). This leaves **176,794 rows**.

## 4. Targets

- `failed_next`: closed within 12 months of the landmark (2.1% of rows), used by the yearly model.
- `failed_24m`: closed within 24 months (4.9% of rows), used by the direct model and for the final evaluation.
- Next year's balance sheet values, used to train the financial forests. They are only available when the company survived and published again (123,922 pairs). A missing next balance sheet does **not** mean the company closed.

## 5. Features

Built by `make_features`:

- every selected balance-sheet field;
- company age at the landmark, and the month the financial year ends;
- four ratios (`DL/EE`, `EC/EE`, `HN/FL`, `FY/FL`) and the logs of `FL` and `EE`, to compare companies of different sizes.

We keep the raw tax codes rather than giving them economic names we have not checked.

## 6. Three fill-rate variants

Many fields are rarely filled. We build three variants that keep only the fields filled in at least **30%, 50% or 70%** of training balance sheets (79, 39 and 29 fields). The variant is chosen on validation, like a model setting.

## 7. Missing values

We use the course's `process_df` (chapter 2): each missing value is replaced by the **training median**, and a `_na` column records that it was missing. Medians are computed on the training split only and reused unchanged for validation, test and the predicted balance sheets, so no information from those sets leaks into training.

## 8. Split

See `split.py` and [training.md](training.md).