from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from heart_transformers import IQRCapper, add_risk_features, ordinal_map


warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "heart_disease_prediction_2026.csv"
MODEL_PATH = ROOT / "heart_model_optuna.joblib"
TARGET = "heart_disease"
MISSING_TEXT = {"", "?", "na", "n/a", "none", "null", "nan", "-", "unknown"}
RANGE_RULES = [
    (r"^age$", 0, 110),
    (r"systolic|ap_hi|sysbp|pressurehigh|trestbps|resting_?bp|^bp$", 70, 250),
    (r"diastolic|ap_lo|diabp|pressurelow", 30, 150),
    (r"hdl", 10, 150),
    (r"ldl", 20, 400),
    (r"chol", 70, 700),
    (r"trigly", 20, 2000),
    (r"glucose|blood_sugar", 40, 600),
    (r"heart_?rate|pulse|impuls|max_?hr|thalach", 25, 230),
    (r"bmi", 12, 80),
    (r"weight", 25, 300),
    (r"sleep", 2, 16),
    (r"waist", 40, 200),
    (r"st_?depression|oldpeak", 0, 10),
]


def clean_dataset(data: pd.DataFrame) -> pd.DataFrame:
    data = data.dropna(subset=[TARGET]).copy()
    if not pd.api.types.is_numeric_dtype(data[TARGET]):
        data[TARGET] = (
            data[TARGET]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"yes", "presence", "positive", "true", "1", "disease"})
            .astype(int)
        )

    for column in data.columns:
        if column != TARGET and not pd.api.types.is_numeric_dtype(data[column]):
            values = data[column].astype("string").str.strip().str.lower()
            values = values.where(~values.isin(MISSING_TEXT), pd.NA)
            data[column] = values.astype(object).where(values.notna(), np.nan)

    data = data.drop_duplicates().reset_index(drop=True)
    ids = [
        column
        for column in data.columns
        if column != TARGET
        and (
            (
                data[column].nunique() == len(data)
                and not pd.api.types.is_float_dtype(data[column])
            )
            or re.fullmatch(r"(patient)?_?id|seqn", column, re.I)
        )
    ]
    data = data.drop(columns=ids)

    for column in data.select_dtypes(include="number").columns.drop(TARGET):
        rule = next(
            (
                (lower, upper)
                for pattern, lower, upper in RANGE_RULES
                if re.search(pattern, column, re.I)
            ),
            None,
        )
        if rule is None or data[column].nunique() <= 6:
            continue
        invalid = (data[column] < rule[0]) | (data[column] > rule[1])
        data.loc[invalid, column] = np.nan

    systolic = next(
        (column for column in data if re.search(r"systolic|ap_hi|pressurehigh", column, re.I)),
        None,
    )
    diastolic = next(
        (column for column in data if re.search(r"diastolic|ap_lo|pressurelow", column, re.I)),
        None,
    )
    if systolic and diastolic:
        invalid = data[diastolic] > data[systolic]
        data.loc[invalid, [systolic, diastolic]] = np.nan
    return data


def metrics(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = probabilities >= threshold
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, probabilities),
    }


def best_f1_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    thresholds = np.linspace(0.05, 0.95, 181)
    scores = [f1_score(y_true, probabilities >= value) for value in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def prepare_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    data = clean_dataset(data)
    cat_cols = [
        column
        for column in data.columns
        if column != TARGET
        and (
            not pd.api.types.is_numeric_dtype(data[column])
            or data[column].nunique() <= 6
        )
    ]
    data, ordinal = ordinal_map(data, cat_cols)
    cat_cols = [column for column in cat_cols if column not in ordinal]
    missing_rates = data.isna().mean()
    for column in [column for column in cat_cols if missing_rates[column] > 0.4]:
        data[column] = data[column].fillna("Missing")
    data = add_risk_features(data)

    features = data.drop(columns=TARGET)
    target = data[TARGET].astype(int)
    for column in cat_cols:
        features[column] = (
            features[column].astype(object).where(features[column].notna(), np.nan)
        )
        features[column] = features[column].astype(str).replace("nan", np.nan)
    numeric_cols = [column for column in features.columns if column not in cat_cols]
    return features, target, numeric_cols, cat_cols


def run() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)
    artifact = joblib.load(MODEL_PATH)
    selected_features = artifact["selected_features"]
    saved_models = artifact["models"]
    model_names = ["LightGBM", "XGBoost", "Logistic Regression"]
    missing_models = [name for name in model_names if name not in saved_models]
    if missing_models:
        raise ValueError(f"Saved ensemble is missing required models: {missing_models}")

    features, target, numeric_cols, cat_cols = prepare_data(data)
    rows = []
    for seed in range(5):
        x_train, x_temporary, y_train, y_temporary = train_test_split(
            features, target, test_size=0.30, stratify=target, random_state=seed
        )
        x_validation, x_test, y_validation, y_test = train_test_split(
            x_temporary,
            y_temporary,
            test_size=0.50,
            stratify=y_temporary,
            random_state=seed,
        )
        preprocessor = ColumnTransformer(
            [
                (
                    "num",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="median")),
                            ("cap", IQRCapper()),
                            ("sc", StandardScaler()),
                        ]
                    ),
                    numeric_cols,
                ),
                (
                    "cat",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="most_frequent")),
                            (
                                "ohe",
                                OneHotEncoder(
                                    drop="if_binary",
                                    handle_unknown="ignore",
                                    sparse_output=False,
                                ),
                            ),
                        ]
                    ),
                    cat_cols,
                ),
            ]
        )
        train_values = preprocessor.fit_transform(x_train)
        validation_values = preprocessor.transform(x_validation)
        test_values = preprocessor.transform(x_test)
        names = [
            name.split("__")[-1] for name in preprocessor.get_feature_names_out()
        ]
        train_frame = pd.DataFrame(train_values, columns=names, index=x_train.index)
        validation_frame = pd.DataFrame(
            validation_values, columns=names, index=x_validation.index
        )
        test_frame = pd.DataFrame(test_values, columns=names, index=x_test.index)
        absent = [name for name in selected_features if name not in train_frame]
        if absent:
            raise ValueError(f"Preprocessor is missing selected features: {absent}")
        train_frame = train_frame.loc[:, selected_features]
        validation_frame = validation_frame.loc[:, selected_features]
        test_frame = test_frame.loc[:, selected_features]

        models = []
        for name in model_names:
            model = clone(saved_models[name])
            if "random_state" in model.get_params():
                model.set_params(random_state=seed)
            model.fit(train_frame, y_train)
            models.append(model)

        validation_probability = np.mean(
            [model.predict_proba(validation_frame)[:, 1] for model in models], axis=0
        )
        threshold = best_f1_threshold(y_validation, validation_probability)
        test_probability = np.mean(
            [model.predict_proba(test_frame)[:, 1] for model in models], axis=0
        )
        row = {"seed": seed, **metrics(y_test, test_probability, threshold)}
        row["threshold"] = threshold
        rows.append(row)
        print(
            f"Seed {seed}: "
            + " | ".join(
                f"{metric}={row[metric]:.4f}"
                for metric in ("accuracy", "precision", "recall", "F1", "ROC-AUC")
            )
        )

    results = pd.DataFrame(rows)
    results.to_csv(ROOT / "five_runs_results.csv", index=False)
    metric_names = ["accuracy", "precision", "recall", "F1", "ROC-AUC"]
    summary = results[metric_names].agg(["mean", "std"]).T
    print("\nFive-run mean ± std:")
    for metric, values in summary.iterrows():
        print(f"{metric}: {values['mean']:.4f} ± {values['std']:.4f}")

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.boxplot(
        [results[metric].values for metric in metric_names],
        tick_labels=metric_names,
        showmeans=True,
    )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Test score")
    axis.set_title("Selected-features ensemble across five stratified splits")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure_dir = ROOT / "figures"
    figure_dir.mkdir(exist_ok=True)
    figure.savefig(figure_dir / "five_runs.png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    return results


if __name__ == "__main__":
    run()
