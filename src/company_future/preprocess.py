"""Feature building and missing-value handling, shared by every split and both prediction steps."""

import numpy as np
import pandas as pd
from eclyon.transforms import process_df


def safe_div(a, b):
    return a.div(b.where(b > 0))


def make_features(states, keys):
    """Never read labels or future accounts from keys."""
    X = states.astype(float).reset_index(drop=True).copy()
    keys = keys.reset_index(drop=True)
    X["age_years"] = (
        pd.to_datetime(keys["landmark_date"]) - pd.to_datetime(keys["dateCreationUniteLegale"])
    ).dt.days / 365.25
    X["statement_month"] = pd.to_datetime(keys["date_cloture_exercice"]).dt.month
    # Ratios/logs reuse the original Part 3 transformations; raw tax codes avoid
    # assigning an unverified economic interpretation to a liasse field.
    for numerator, denominator in (("DL", "EE"), ("EC", "EE"), ("HN", "FL"), ("FY", "FL")):
        if numerator in states and denominator in states:
            X[f"ratio_{numerator}_{denominator}"] = safe_div(X[numerator], X[denominator])
    for column in ("FL", "EE"):
        if column in states:
            X[f"log_{column}"] = np.log1p(X[column].clip(lower=0))
    return X.replace([np.inf, -np.inf], np.nan)


def prepare_X(features, medians):
    """Apply the course's process_df with training-only missing-value statistics."""
    features = features.loc[:, medians.index].astype(float)
    X, _, _ = process_df(features, na_dict=medians.to_dict(), skip_flds=[], ignore_flds=[])
    return X