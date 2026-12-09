"""Run from the repository root: python -m unittest discover -s tests."""
import unittest
import numpy as np
import pandas as pd
from company_future.preprocess import make_features, prepare_X
from company_future.train import predict_finances, predict_recursive


class ConstantRegressor:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


class RecordingClassifier:
    classes_ = np.array([0, 1])

    def __init__(self):
        self.inputs = []

    def predict_proba(self, X):
        self.inputs.append(X.copy())
        p = X["FL"].to_numpy() / 100
        return np.column_stack([1 - p, p])


class RecursiveTests(unittest.TestCase):
    def setUp(self):
        self.states = pd.DataFrame({"FL": [10., 20.]})
        self.keys = pd.DataFrame({
            "landmark_date": pd.to_datetime(["2020-06-30"] * 2),
            "date_cloture_exercice": pd.to_datetime(["2019-12-31"] * 2),
            "dateCreationUniteLegale": pd.to_datetime(["2018-01-01"] * 2),
        })
        self.medians = make_features(self.states, self.keys).median()

    def test_future_labels_never_enter_features(self):
        extra = self.keys.assign(failed_next=1, failed_24m=1, closure_date="1900-01-01")
        pd.testing.assert_frame_equal(make_features(self.states, self.keys), make_features(self.states, extra))

    def test_change_is_added_and_reinjected(self):
        models = {"FL": {"kind": "change", "model": ConstantRegressor(10)}}
        classifier = RecordingClassifier()
        p, future, p1, p2 = predict_recursive(classifier, models, self.states, self.keys, self.medians)
        self.assertEqual(future.FL.tolist(), [20, 30])
        self.assertEqual(classifier.inputs[1].FL.tolist(), [20, 30])
        self.assertTrue((classifier.inputs[1].age_years > classifier.inputs[0].age_years).all())
        np.testing.assert_allclose(p, [.28, .44])
        np.testing.assert_allclose(p, p1 + (1 - p1) * p2)

    def test_missingness_scenario_and_no_input_mutation(self):
        states = self.states.copy()
        states.loc[0, "FL"] = np.nan
        original = states.copy()
        model = RecordingClassifier()
        predict_recursive(model, {"FL": {"kind": "level", "model": ConstantRegressor(30)}},
                          states, self.keys, self.medians, preserve_missing=True)
        self.assertTrue(model.inputs[1].loc[0, "FL_na"])
        self.assertEqual(model.inputs[1].loc[0, "FL"], self.medians.FL)
        pd.testing.assert_frame_equal(states, original)

    def test_persistence_and_partial_change(self):
        X = prepare_X(make_features(self.states, self.keys), self.medians)
        future = predict_finances({"FL": {"kind": "persistence", "model": None}},
                                  X, self.states, self.medians)
        pd.testing.assert_frame_equal(future, self.states)
        _, future, _, _ = predict_recursive(RecordingClassifier(),
            {"FL": {"kind": "change", "model": ConstantRegressor(10)}},
            self.states, self.keys, self.medians, blend=0.5)
        self.assertEqual(future.FL.tolist(), [15, 25])


if __name__ == "__main__":
    unittest.main()
