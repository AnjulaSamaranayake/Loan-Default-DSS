"""
Shared utilities for the loan-default ML pipeline.

Single source of truth for:
  1. Feature decisions (which columns are modelled, which are excluded, which are engineered)
  2. The stratified train / validation / test split
  3. Preprocessing + model pipelines (leakage-safe: fitted inside each training fold)
  4. Default-class evaluation (class 0 = default is the POSITIVE class everywhere)
  5. Experiment logging helpers

Target encoding: loan_paid_back  0 = default, 1 = repaid
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# --------------------------------------------------------------------------- #
# 0. Global constants
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TARGET = "loan_paid_back"
DEFAULT_CLASS = 0  # class 0 = default = the positive class for all primary metrics
N_CV_FOLDS = 5

TEST_SIZE = 0.20  # 4,000 of 20,000  (identical to the original 80/20 split)
VALIDATION_SIZE_OF_REMAINDER = 0.20  # 3,200 of the remaining 16,000

# --------------------------------------------------------------------------- #
# 1. Feature decisions
# --------------------------------------------------------------------------- #
# Numerical features used for modelling (annual_income is excluded, see below)
NUMERICAL_FEATURES = [
    "age",
    "monthly_income",
    "debt_to_income_ratio",
    "credit_score",
    "loan_amount",
    "interest_rate",
    "loan_term",
    "installment",
    "num_of_open_accounts",
    "total_credit_limit",
    "current_balance",
    "delinquency_history",
    "public_records",
    "num_of_delinquencies",
]

# Categorical features used for modelling (grade_subgrade is excluded, see below)
CATEGORICAL_FEATURES = [
    "gender",
    "marital_status",
    "education_level",
    "employment_status",
    "loan_purpose",
]

# The two engineered ratios retained for the planned experiments
ENGINEERED_FEATURES = [
    "installment_to_monthly_income_ratio",
    "credit_utilisation_ratio",
]

FEATURE_DECISIONS = pd.DataFrame(
    [
        ("annual_income", "Exclude",
         "Equals monthly_income x 12 in all 20,000 records (dataset-specific redundancy). "
         "monthly_income is retained."),
        ("grade_subgrade", "Exclude (not matched for sri lanka from research)",
         "Grade / sub-grade removed from the modelling feature set. "
         "The raw dataset is preserved unchanged."),
        ("installment_to_monthly_income_ratio", "Retain for experiments",
         "evaluate with the other models."),
        ("credit_utilisation_ratio", "Retain for experiments",
         "Supervisor confirmed (7 Dec 2026): evaluate with the other models."),
        ("loan_to_income_ratio", "Exclude",
         "Rejected earlier: r = 0.9717 with installment_to_monthly_income_ratio."),
    ],
    columns=["Feature", "Decision", "Rationale"],
)

FEATURE_CONFIGS = {
    "original": "Selected original features (no engineered ratios)",
    "engineered": "Selected original features + both engineered ratios",
}


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the two retained engineered ratios added.

    The formulas are stateless row-wise ratios (nothing is learned from data),
    so computing them before the train / validation / test split cannot leak.
    """
    out = df.copy()
    out["installment_to_monthly_income_ratio"] = out["installment"] / out["monthly_income"]
    out["credit_utilisation_ratio"] = np.where(
        out["total_credit_limit"] > 0,
        out["current_balance"] / out["total_credit_limit"],
        0.0,
    )
    return out


def get_feature_lists(config: str) -> tuple[list[str], list[str]]:
    """Return (numerical, categorical) feature lists for a feature configuration."""
    if config == "original":
        return list(NUMERICAL_FEATURES), list(CATEGORICAL_FEATURES)
    if config == "engineered":
        return list(NUMERICAL_FEATURES) + list(ENGINEERED_FEATURES), list(CATEGORICAL_FEATURES)
    raise ValueError(f"Unknown feature configuration: {config!r} (use {list(FEATURE_CONFIGS)})")


def prepare_features(df_raw: pd.DataFrame, config: str) -> pd.DataFrame:
    """Raw dataframe -> modelling feature frame (row index preserved)."""
    num, cat = get_feature_lists(config)
    df = add_engineered_features(df_raw) if config == "engineered" else df_raw
    return df[num + cat].copy()


def select_categorical_columns(df: pd.DataFrame) -> list[str]:
    """Explicit dtype selection that does not silently miss string / category columns."""
    return list(df.select_dtypes(include=["object", "string", "category"]).columns)


# --------------------------------------------------------------------------- #
# 2. Train / validation / test split
# --------------------------------------------------------------------------- #
def create_splits(y: pd.Series) -> dict[str, np.ndarray]:
    """Stratified 64 / 16 / 20 split that returns record INDEX labels.

    Step 1 is the same call used originally (test_size=0.2, random_state=42, stratified),
    so the 4,000-record test partition is unchanged. Step 2 splits the remaining 16,000
    records into 12,800 training and 3,200 validation records.
    """
    if not y.index.is_unique:
        raise ValueError("y.index must be unique so partitions can be identified by record index.")

    trainval_idx, test_idx = train_test_split(
        y.index.to_numpy(), test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    train_idx, val_idx = train_test_split(
        trainval_idx,
        test_size=VALIDATION_SIZE_OF_REMAINDER,
        random_state=RANDOM_STATE,
        stratify=y.loc[trainval_idx],
    )
    return {"train": np.sort(train_idx), "validation": np.sort(val_idx), "test": np.sort(test_idx)}


def check_partitions(splits: dict[str, np.ndarray], y: pd.Series) -> pd.DataFrame:
    """Assert partitions are disjoint and complete; return a summary table."""
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = np.intersect1d(splits[a], splits[b])
            assert overlap.size == 0, f"{a} and {b} share {overlap.size} records"
    union = np.sort(np.concatenate([splits[n] for n in names]))
    assert np.array_equal(union, np.sort(y.index.to_numpy())), "Partitions do not cover the dataset"

    rows = []
    for n in names:
        ys = y.loc[splits[n]]
        rows.append({
            "Partition": n,
            "Records": len(ys),
            "Share of data (%)": round(100 * len(ys) / len(y), 2),
            "Default (0)": int((ys == 0).sum()),
            "Repaid (1)": int((ys == 1).sum()),
            "Default rate (%)": round(100 * (ys == 0).mean(), 2),
        })
    return pd.DataFrame(rows)


def save_splits(splits: dict[str, np.ndarray], directory: str | Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, idx in splits.items():
        pd.Series(idx, name="record_index").to_csv(directory / f"{name}_index.csv", index=False)
    summary = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "validation_size_of_remainder": VALIDATION_SIZE_OF_REMAINDER,
        "sizes": {k: int(len(v)) for k, v in splits.items()},
    }
    (directory / "split_summary.json").write_text(json.dumps(summary, indent=2))


def load_splits(directory: str | Path, names=("train", "validation", "test")) -> dict[str, np.ndarray]:
    directory = Path(directory)
    return {n: pd.read_csv(directory / f"{n}_index.csv")["record_index"].to_numpy() for n in names}


# --------------------------------------------------------------------------- #
# 3. Pipelines
# --------------------------------------------------------------------------- #
def build_preprocessor(num_features, cat_features, scale_numeric: bool = True) -> ColumnTransformer:
    """Numerical scaling (optional) + one-hot encoding. Fit it ONLY inside a Pipeline / on train data.

    scale_numeric=True  -> Logistic Regression (scale-sensitive)
    scale_numeric=False -> tree-based models (Random Forest, XGBoost, LightGBM)

    Encoder output is deliberately left sparse (OneHotEncoder default); the ColumnTransformer
    returns a sparse matrix only when its density is below 0.3, otherwise a dense array.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler() if scale_numeric else "passthrough", list(num_features)),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), list(cat_features)),
        ],
        sparse_threshold=0.3,
    )


def build_pipeline(estimator, num_features, cat_features, scale_numeric: bool = True):
    """sklearn Pipeline: preprocessing is re-fitted on each training fold."""
    return Pipeline([
        ("preprocess", build_preprocessor(num_features, cat_features, scale_numeric)),
        ("model", estimator),
    ])


def build_smotenc_pipeline(estimator, num_features, cat_features, k_neighbors: int = 5):
    """imbalanced-learn Pipeline: SMOTENC runs only on the training data passed to .fit().

    Steps
      encode : scale numerics (SMOTENC uses distances) + ordinal-code categoricals
               (an integer representation the sampler can handle)
      smotenc: oversample the minority class (categorical columns flagged by position)
      onehot : one-hot the ordinal-coded categoricals
      model  : the estimator
    Validation / test data only pass through encode -> onehot -> model; they are never resampled.
    """
    n_num, n_cat = len(num_features), len(cat_features)
    encode = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(num_features)),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
             list(cat_features)),
        ],
        sparse_threshold=0,
    )
    onehot = ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(range(n_num))),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True),
             list(range(n_num, n_num + n_cat))),
        ],
        sparse_threshold=0.3,
    )
    sampler = SMOTENC(
        categorical_features=list(range(n_num, n_num + n_cat)),
        k_neighbors=k_neighbors,
        random_state=RANDOM_STATE,
    )
    return ImbPipeline([
        ("encode", encode),
        ("smotenc", sampler),
        ("onehot", onehot),
        ("model", estimator),
    ])


def get_transformed_feature_names(pipeline, num_features, cat_features) -> list[str]:
    """Feature names after preprocessing, for a plain or a SMOTENC pipeline."""
    steps = pipeline.named_steps
    if "preprocess" in steps:
        return list(steps["preprocess"].get_feature_names_out())
    ordinal = steps["encode"].named_transformers_["cat"]
    names = [f"num__{c}" for c in num_features]
    for col, cats in zip(cat_features, ordinal.categories_):
        names += [f"cat__{col}_{c}" for c in cats]
    return names


def compare_feature_names(names_a, names_b) -> dict[str, list[str]]:
    """Exactly which transformed columns are only in A, only in B, or shared."""
    a, b = set(names_a), set(names_b)
    return {
        "only_in_a": sorted(a - b),
        "only_in_b": sorted(b - a),
        "shared": sorted(a & b),
    }


class DefaultPositiveClassifier(ClassifierMixin, BaseEstimator):
    """Generic wrapper that treats DEFAULT_CLASS (0) as internal positive class (1).

    Used for gradient-boosted estimators (e.g. XGBoost, LightGBM) whose
    ``scale_pos_weight`` parameter weights internal class 1, while keeping
    external labels and ``classes_`` as ``[0, 1]`` (0 = default, 1 = repaid).
    """

    def __init__(
        self,
        estimator_cls=None,
        estimator_params=None,
        imbalance_strategy: str = "baseline",
    ):
        self.estimator_cls = estimator_cls
        self.estimator_params = estimator_params
        self.imbalance_strategy = imbalance_strategy

    def fit(self, X, y):
        y = np.asarray(y)
        y_internal = (y == DEFAULT_CLASS).astype(int)

        if self.imbalance_strategy == "class_weighted":
            n_default = np.sum(y == DEFAULT_CLASS)
            n_repaid = np.sum(y != DEFAULT_CLASS)
            self.scale_pos_weight_ = float(n_repaid / n_default)
        else:
            self.scale_pos_weight_ = 1.0

        params = dict(self.estimator_params or {})
        params["scale_pos_weight"] = self.scale_pos_weight_
        self.model_ = self.estimator_cls(**params)
        self.model_.fit(X, y_internal)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        internal_proba = self.model_.predict_proba(X)
        return np.column_stack([internal_proba[:, 1], internal_proba[:, 0]])

    def predict(self, X):
        internal_pred = self.model_.predict(X)
        return np.where(internal_pred == 1, 0, 1)


# --------------------------------------------------------------------------- #
# 4. Default-class evaluation (class 0 = positive class)
# --------------------------------------------------------------------------- #
METRIC_COLUMNS = [
    "Accuracy",
    "Default_Precision",
    "Default_Recall",
    "Default_F1",
    "Default_ROC_AUC",
    "Default_PR_AUC",
]


def default_probability(model, X) -> np.ndarray:
    """P(default) taken from the column that matches class 0 in model.classes_."""
    default_index = list(model.classes_).index(DEFAULT_CLASS)
    return model.predict_proba(X)[:, default_index]


def evaluate_predictions(y_true, y_pred, p_default) -> dict:
    """Primary metrics with default (class 0) as the positive class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_default = (y_true == DEFAULT_CLASS).astype(int)
    pred_default = y_pred == DEFAULT_CLASS
    true_default = y_true == DEFAULT_CLASS
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Default_Precision": precision_score(y_true, y_pred, pos_label=DEFAULT_CLASS, zero_division=0),
        "Default_Recall": recall_score(y_true, y_pred, pos_label=DEFAULT_CLASS, zero_division=0),
        "Default_F1": f1_score(y_true, y_pred, pos_label=DEFAULT_CLASS, zero_division=0),
        "Default_ROC_AUC": roc_auc_score(y_default, p_default),
        "Default_PR_AUC": average_precision_score(y_default, p_default),
        # Confusion counts, default as the positive class
        "Defaults_Caught": int((pred_default & true_default).sum()),
        "Defaults_Missed": int((~pred_default & true_default).sum()),
        "False_Alarms": int((pred_default & ~true_default).sum()),
        "Repaid_Correct": int((~pred_default & ~true_default).sum()),
    }


def evaluate_model(model, X, y) -> dict:
    """Evaluate a fitted model on (X, y) using default-class metrics."""
    return evaluate_predictions(y, model.predict(X), default_probability(model, X))


def prediction_frame(model, X, y) -> pd.DataFrame:
    """Per-record predictions identified by the record index (for later error analysis)."""
    p = default_probability(model, X)
    return pd.DataFrame(
        {"y_true": np.asarray(y), "y_pred": model.predict(X), "p_default": p},
        index=X.index,
    ).rename_axis("record_index")


def cross_validate_pipeline(pipeline, X, y, n_splits: int = N_CV_FOLDS):
    """Stratified CV where EVERY step (incl. SMOTENC) is re-fitted on each training fold only.

    Returns (mean_metrics: dict, per_fold: DataFrame).
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for fold, (tr, va) in enumerate(cv.split(X, y), start=1):
        model = clone(pipeline)
        model.fit(X.iloc[tr], y.iloc[tr])
        m = evaluate_model(model, X.iloc[va], y.iloc[va])
        rows.append({"Fold": fold, **m})
    folds = pd.DataFrame(rows)
    return folds[METRIC_COLUMNS].mean().to_dict(), folds


# --------------------------------------------------------------------------- #
# 5. Experiment logging
# --------------------------------------------------------------------------- #
def describe_hyperparameters(pipeline) -> str:
    """Estimator + sampler settings as a JSON string for the results table."""
    params = {}
    model = pipeline.named_steps["model"]
    params["model"] = type(model).__name__
    params.update({k: v for k, v in model.get_params().items()
                   if isinstance(v, (int, float, str, bool, type(None)))})
    if isinstance(model, DefaultPositiveClassifier):
        if model.estimator_cls is not None:
            params["wrapped_estimator"] = model.estimator_cls.__name__
        if model.estimator_params:
            params.update({k: v for k, v in model.estimator_params.items()
                           if isinstance(v, (int, float, str, bool, type(None)))})
    if hasattr(model, "scale_pos_weight_"):
        params["scale_pos_weight"] = model.scale_pos_weight_
    if "smotenc" in pipeline.named_steps:
        s = pipeline.named_steps["smotenc"]
        params["sampler"] = {"name": "SMOTENC", "k_neighbors": s.k_neighbors,
                             "random_state": s.random_state}
    return json.dumps(params, default=str, sort_keys=True)


def result_row(experiment, model_name, feature_config, imbalance_strategy, pipeline,
               n_features, split_details, cv_details, stage, metrics) -> dict:
    """One row of the structured experiment-results table."""
    return {
        "Experiment": experiment,
        "Model": model_name,
        "Feature_Config": feature_config,
        "Imbalance_Strategy": imbalance_strategy,
        "Stage": stage,
        "N_Transformed_Features": n_features,
        "Split": split_details,
        "CV": cv_details,
        "Hyperparameters": describe_hyperparameters(pipeline),
        **{k: metrics[k] for k in metrics},
    }
