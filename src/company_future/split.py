"""Train / validation / test split: disjoint companies and strict calendar windows."""

import numpy as np
from sklearn.model_selection import train_test_split


def split_companies(panel, valid_start, test_start, snapshot, random_state=42):
    """Split companies 60/20/20, then keep only the rows whose dates fit each split's window.

    Returns a dict with the "train", "valid", "test" and "annual_train" tables.
    """
    sirens = sorted(panel["siren"].unique())
    train_ids, other_ids = train_test_split(sirens, test_size=0.4, random_state=random_state)
    valid_ids, test_ids = train_test_split(other_ids, test_size=0.5, random_state=random_state)
    groups = {"train": set(train_ids), "valid": set(valid_ids), "test": set(test_ids)}
    assert not (groups["train"] & groups["valid"] or groups["train"] & groups["test"]
                or groups["valid"] & groups["test"])
    windows = {
        "train": panel["horizon_end"] < valid_start,
        "valid": (panel["landmark_date"] >= valid_start) & (panel["horizon_end"] < test_start),
        "test": (panel["landmark_date"] >= test_start) & (panel["horizon_end"] <= snapshot),
    }
    splits = {}
    for name in groups:
        splits[name] = panel.loc[panel["siren"].isin(groups[name]) & windows[name]].reset_index(drop=True)
        if splits[name].empty or splits[name]["failed_next"].nunique() != 2:
            raise ValueError(f"Insufficient rows or classes in {name}: increase sample size/check dates.")
    # Annual learning needs only one year before the validation boundary.
    annual_mask = panel["siren"].isin(groups["train"]) & (panel["step_end"] < valid_start)
    splits["annual_train"] = panel.loc[annual_mask].reset_index(drop=True)
    splits["annual_train"].loc[splits["annual_train"]["horizon_end"] >= valid_start, "failed_24m"] = np.nan
    assert set(splits["train"]["source_row"]).issubset(set(splits["annual_train"]["source_row"]))
    return splits