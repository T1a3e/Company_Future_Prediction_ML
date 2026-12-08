"""Shared transformations for observed and recursively predicted financial states."""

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


def advance_keys(keys):
    result = keys.copy()
    for column in ("landmark_date", "date_cloture_exercice"):
        result[column] = pd.to_datetime(result[column]) + pd.DateOffset(years=1)
    return result


def closure_probability(model, X):
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(X))
    return model.predict_proba(X)[:, classes.index(1)]


def predict_finances(regressors, X, states, medians):
    """Each code uses a level forest, a change forest, or persistence."""
    baseline = states.reset_index(drop=True).fillna(medians)
    predicted = {}
    for code in states.columns:
        specification = regressors[code]
        if specification["kind"] == "persistence":
            predicted[code] = baseline[code].to_numpy()
        else:
            values = specification["model"].predict(X)
            if specification["kind"] == "change":
                values = values + baseline[code].to_numpy()
            predicted[code] = values
    return pd.DataFrame(predicted)


def predict_recursive(classifier, regressors, states, keys, medians,
                      preserve_missing=True, blend=1.0):
    """Two annual risks; the second input contains predicted financial values only."""
    X0 = prepare_X(make_features(states, keys), medians)
    predicted_states = predict_finances(regressors, X0, states, medians)
    baseline = states.reset_index(drop=True).fillna(medians)
    predicted_states = baseline + blend * (predicted_states - baseline)
    # Missingness is a scenario assumption, never obtained from a future report.
    classifier_states = predicted_states.mask(states.reset_index(drop=True).isna()) if preserve_missing else predicted_states
    X1 = prepare_X(make_features(classifier_states, advance_keys(keys)), medians)
    p1 = closure_probability(classifier, X0)
    p2_given_alive = closure_probability(classifier, X1)
    p24 = p1 + (1 - p1) * p2_given_alive
    assert np.isfinite(predicted_states.to_numpy()).all()
    assert np.isfinite(p24).all() and ((0 <= p24) & (p24 <= 1)).all()
    return p24, predicted_states, p1, p2_given_alive
