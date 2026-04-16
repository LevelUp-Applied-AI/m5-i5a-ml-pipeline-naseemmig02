"""
Optional challenge extensions for Integration 5A.

Tier 1:
- Per-class analysis using out-of-fold predictions and classification_report.

Tier 2:
- Reusable pipeline factory plus optional feature engineering for numeric inputs.

Tier 3:
- Custom stratified k-fold CV implementation using only NumPy/pandas split logic.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    classification_report,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from evaluation_pipeline import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    define_models,
    load_and_prepare,
)


def build_pipeline(model, numeric_features, categorical_features, use_feature_engineering=False):
    """Build a preprocessing + model pipeline from arguments.

    Args:
        model: sklearn estimator.
        numeric_features: list[str] numeric column names.
        categorical_features: list[str] categorical column names.
        use_feature_engineering: if True, add numeric interaction/polynomial features.

    Returns:
        sklearn Pipeline.
    """
    if use_feature_engineering:
        numeric_transformer = Pipeline(
            steps=[
                (
                    "poly",
                    PolynomialFeatures(
                        degree=2,
                        interaction_only=True,
                        include_bias=False,
                    ),
                ),
                ("scale", StandardScaler()),
            ]
        )
    else:
        numeric_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def build_factory_models(use_feature_engineering=False):
    """Create the same 5 model configurations using the factory."""
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression, RidgeClassifier

    return {
        "LogReg_default": build_pipeline(
            LogisticRegression(
                C=1.0,
                random_state=42,
                max_iter=1000,
                class_weight="balanced",
            ),
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            use_feature_engineering=use_feature_engineering,
        ),
        "LogReg_L1": build_pipeline(
            LogisticRegression(
                C=0.1,
                penalty="l1",
                solver="saga",
                random_state=42,
                max_iter=1000,
                class_weight="balanced",
            ),
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            use_feature_engineering=use_feature_engineering,
        ),
        "RidgeClassifier": build_pipeline(
            RidgeClassifier(alpha=1.0, random_state=42, class_weight="balanced"),
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            use_feature_engineering=use_feature_engineering,
        ),
        "Dummy_most_frequent": build_pipeline(
            DummyClassifier(strategy="most_frequent"),
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            use_feature_engineering=use_feature_engineering,
        ),
        "Dummy_stratified": build_pipeline(
            DummyClassifier(strategy="stratified", random_state=42),
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            use_feature_engineering=use_feature_engineering,
        ),
    }


def per_class_oof_reports(models, X_train, y_train, cv=5, random_state=42):
    """Generate full per-class reports from out-of-fold predictions.

    Returns:
        dict[str, dict]: model_name -> classification_report(output_dict=True)
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    reports = {}
    for name, pipeline in models.items():
        y_pred = cross_val_predict(pipeline, X_train, y_train, cv=skf, n_jobs=-1)
        reports[name] = classification_report(
            y_train, y_pred, output_dict=True, zero_division=0
        )
    return reports


def minority_class_summary(reports, minority_label="1"):
    """Convert report dicts into a compact minority-class metric table."""
    rows = []
    for name, report in reports.items():
        rows.append(
            {
                "model": name,
                "minority_precision": report[minority_label]["precision"],
                "minority_recall": report[minority_label]["recall"],
                "minority_f1": report[minority_label]["f1-score"],
                "support": report[minority_label]["support"],
            }
        )
    return pd.DataFrame(rows).sort_values("minority_f1", ascending=False).reset_index(drop=True)


def compare_feature_engineering(X_train, y_train, cv=5, random_state=42):
    """Compare models with and without numeric interaction features."""
    scoring = {
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    rows = []
    for setting_name, use_fe in [("baseline", False), ("feature_engineering", True)]:
        models = build_factory_models(use_feature_engineering=use_fe)
        for model_name, pipeline in models.items():
            scores = cross_validate(
                pipeline, X_train, y_train, cv=skf, scoring=scoring, n_jobs=-1
            )
            rows.append(
                {
                    "setting": setting_name,
                    "model": model_name,
                    "precision_mean": np.mean(scores["test_precision"]),
                    "recall_mean": np.mean(scores["test_recall"]),
                    "f1_mean": np.mean(scores["test_f1"]),
                }
            )
    return pd.DataFrame(rows)


def _build_stratified_folds(y, k, random_state=42):
    """Build stratified fold index assignments with NumPy/pandas only."""
    y = np.asarray(y)
    n_samples = len(y)
    unique_classes, counts = np.unique(y, return_counts=True)
    if k < 2:
        raise ValueError("k must be at least 2.")
    if np.any(counts < k):
        raise ValueError("Each class must have at least k members for stratified k-fold.")

    rng = np.random.default_rng(random_state)
    fold_bins = [[] for _ in range(k)]

    for cls in unique_classes:
        cls_idx = np.where(y == cls)[0]
        shuffled = rng.permutation(cls_idx)
        for i, idx in enumerate(shuffled):
            fold_bins[i % k].append(int(idx))

    folds = []
    all_idx = np.arange(n_samples)
    for test_idx_list in fold_bins:
        test_idx = np.array(sorted(test_idx_list), dtype=int)
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[test_idx] = False
        train_idx = all_idx[train_mask]
        folds.append((train_idx, test_idx))
    return folds


def custom_stratified_kfold_cv(X, y, model, k=5, random_state=42, scorer=None):
    """Custom stratified k-fold CV using manual fold assignments.

    Args:
        X: pandas DataFrame or NumPy array.
        y: pandas Series/array of binary or multiclass targets.
        model: estimator/pipeline with fit/predict.
        k: number of folds.
        random_state: random seed used for fold assignment.
        scorer: callable(y_true, y_pred) -> float. Defaults to f1_score.

    Returns:
        scores: np.ndarray of length k.
        fold_indices: list[(train_idx, test_idx)] used for testing/inspection.
    """
    if scorer is None:
        scorer = lambda yt, yp: f1_score(yt, yp, zero_division=0)

    folds = _build_stratified_folds(y, k=k, random_state=random_state)
    y_array = np.asarray(y)
    scores = []

    for train_idx, test_idx in folds:
        estimator = clone(model)
        if isinstance(X, pd.DataFrame):
            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]
        else:
            X_train = X[train_idx]
            X_test = X[test_idx]
        y_train = y_array[train_idx]
        y_test = y_array[test_idx]
        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        scores.append(scorer(y_test, y_pred))

    return np.array(scores), folds


def compare_custom_vs_sklearn(X, y, model, k=5, random_state=42):
    """Return custom-vs-sklearn CV scores for side-by-side validation."""
    custom_scores, _ = custom_stratified_kfold_cv(
        X, y, model, k=k, random_state=random_state
    )
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    sklearn_scores = cross_validate(
        model,
        X,
        y,
        cv=skf,
        scoring={"f1": make_scorer(f1_score, zero_division=0)},
        n_jobs=-1,
    )["test_f1"]
    return custom_scores, sklearn_scores


if __name__ == "__main__":
    X, y = load_and_prepare()
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Tier 1
    print("\n=== Tier 1: Per-class OOF analysis ===")
    base_models = define_models()
    reports = per_class_oof_reports(base_models, X_train, y_train)
    per_class_df = minority_class_summary(reports, minority_label="1")
    print(per_class_df.to_string(index=False))
    if {"LogReg_default", "LogReg_L1"}.issubset(set(per_class_df["model"])):
        default_recall = per_class_df.loc[
            per_class_df["model"] == "LogReg_default", "minority_recall"
        ].iloc[0]
        l1_recall = per_class_df.loc[
            per_class_df["model"] == "LogReg_L1", "minority_recall"
        ].iloc[0]
        print(
            "\nLogReg default vs L1 minority recall: "
            f"{default_recall:.3f} -> {l1_recall:.3f}"
        )

    # Tier 2
    print("\n=== Tier 2: Feature engineering comparison ===")
    fe_comparison = compare_feature_engineering(X_train, y_train)
    print(fe_comparison.to_string(index=False))

    # Tier 3
    print("\n=== Tier 3: Custom stratified CV vs sklearn ===")
    real_models = {k: v for k, v in base_models.items() if "dummy" not in k.lower()}
    demo_model_name = sorted(real_models.keys())[0]
    demo_model = real_models[demo_model_name]
    custom_scores, sklearn_scores = compare_custom_vs_sklearn(
        X_train, y_train, demo_model, k=5, random_state=42
    )
    print(f"Demo model: {demo_model_name}")
    print(f"Custom scores:  {np.round(custom_scores, 4)}")
    print(f"Sklearn scores: {np.round(sklearn_scores, 4)}")
    print(
        f"Mean difference: {abs(custom_scores.mean() - sklearn_scores.mean()):.4f}"
    )
