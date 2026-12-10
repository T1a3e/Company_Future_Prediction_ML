# Overview

## Objective

We predict whether a young French company **closes within 24 months**, starting from one of its published balance sheets.

We compare two approaches:

- **Direct:** one classifier predicts closure within 24 months from the current balance sheet.
- **Recursive:** a classifier predicts closure within the next 12 months, random forests predict next year's balance sheet, and the same classifier is applied again on the predicted balance sheet. The two yearly risks are combined:
  `P(closed within 24 months) = p1 + (1 - p1) × p2`

The question is whether working year by year, with predicted finances, does better than predicting two years at once.

## Expected added value

An early-warning score helps a lender, supplier or support organisation decide which young companies to look at first. Because only about 5% of these companies close within two years, the useful question is how well the model ranks the risky ones at the top, not its accuracy.

## Data

- **Sirene register** (INSEE, via data.gouv.fr): `stock-stockunitelegale-parquet.parquet`. It gives each company's creation date, legal category and administrative state. A company in state `C` (ceased) has a closure date.
- **Detailed financial statements** (data.gouv.fr): `export-detail-bilan.parquet`. It gives the published balance sheets, with each tax-form field (`liasse` code) as a value.

Both files are joined on the company identifier (`siren`).

## What "closure" means

Closure is the administrative cessation recorded in Sirene. It is not necessarily a bankruptcy: a company can close voluntarily. Staying open does not mean a company is successful.

## Who the results describe

Only companies that publish full (type C) public accounts can be modelled: about 65,000 of the 500,000 sampled companies. The results describe these companies, not all young French firms.