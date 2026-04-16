"""Tests for Tier 3 custom stratified CV engine."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from challenge_extensions import _build_stratified_folds, custom_stratified_kfold_cv
from evaluation_pipeline import define_models, load_and_prepare

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "telecom_churn.csv"
)


def test_custom_cv_returns_correct_number_of_folds_and_scores():
    X, y = load_and_prepare(DATA_PATH)
    model = define_models()["LogReg_default"]
    k = 5
    scores, folds = custom_stratified_kfold_cv(X, y, model, k=k, random_state=42)

    assert len(scores) == k
    assert len(folds) == k
    assert all(0 <= s <= 1 for s in scores)


def test_custom_cv_has_non_overlapping_test_sets():
    _, y = load_and_prepare(DATA_PATH)
    k = 5
    folds = _build_stratified_folds(y, k=k, random_state=42)

    seen = set()
    total_test = 0
    for _, test_idx in folds:
        total_test += len(test_idx)
        for idx in test_idx:
            assert idx not in seen, "Test indices overlap across folds."
            seen.add(int(idx))

    assert total_test == len(y), "Each sample should appear in test exactly once."


def test_custom_cv_preserves_class_ratios_within_each_fold():
    _, y = load_and_prepare(DATA_PATH)
    y = np.asarray(y)
    global_positive_ratio = y.mean()
    folds = _build_stratified_folds(y, k=5, random_state=42)

    for _, test_idx in folds:
        fold_ratio = y[test_idx].mean()
        assert abs(fold_ratio - global_positive_ratio) < 0.03, (
            "Fold class ratio drift is too high for stratified splitting."
        )


def test_custom_cv_raises_when_class_has_fewer_members_than_k():
    y = np.array([0, 0, 0, 1])
    with pytest.raises(ValueError):
        _build_stratified_folds(y, k=3, random_state=42)
