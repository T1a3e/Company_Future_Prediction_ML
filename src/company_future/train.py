"""Candidate models and the recursive (year-by-year) prediction."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from company_future.preprocess import make_features, prepare_X


def classifier_for(name):
    """The four candidate closure classifiers compared on validation."""
    if name == "tree":
        return DecisionTreeClassifier(max_depth=5, min_samples_leaf=15, random_state=42)
    depth, leaf = {"forest_regularized": (5, 30), "forest_small": (8, 10), "forest_deeper": (16, 5)}[name]
    return RandomForestClassifier(n_estimators=100, max_depth=depth,
                                  min_samples_leaf=leaf, max_features=0.7,
                                  random_state=42, n_jobs=-1)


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