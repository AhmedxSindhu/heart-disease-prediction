from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from heart_transformers import add_risk_features, ordinal_map


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "heart_disease_prediction_2026.csv"
MODEL_PATH = ROOT / "heart_model_optuna.joblib"
TARGET = "heart_disease"
MISSING_TEXT = {"", "?", "na", "n/a", "none", "null", "nan", "-", "unknown"}
INPUT_SECTIONS = (
    ("Basic", ("age", "sex", "bmi", "sleep_hours", "stress_level", "smoking_status")),
    (
        "Medical history",
        (
            "hypertension",
            "diabetes",
            "family_history",
            "previous_heart_event",
            "fasting_blood_sugar",
        ),
    ),
    ("Clinical measurements", ("resting_bp", "cholesterol", "avg_resting_hr", "hrv_score")),
    (
        "Stress test / ECG",
        ("max_heart_rate", "exercise_angina", "st_depression", "st_slope", "resting_ecg"),
    ),
)
VISIBLE_INPUTS = tuple(
    column for _, columns in INPUT_SECTIONS for column in columns
)
HIDDEN_INPUTS = ("region", "income_level", "diet_quality", "alcohol_intake", "physical_activity")
TOGGLE_INPUTS = {
    "hypertension",
    "diabetes",
    "family_history",
    "previous_heart_event",
    "fasting_blood_sugar",
    "exercise_angina",
}
INPUT_LABELS = {
    "hypertension": "Hypertension (Yes/No)",
    "diabetes": "Diabetes (Yes/No)",
    "family_history": "Family history (Yes/No)",
    "previous_heart_event": "Previous heart event (Yes/No)",
    "fasting_blood_sugar": "Fasting blood sugar > 120 mg/dL",
    "exercise_angina": "Exercise angina (Yes/No)",
}
INPUT_HELP = {
    "age": "Age in years.",
    "sex": "Sex category recorded in the source dataset.",
    "bmi": "Body mass index (kg/m²).",
    "sleep_hours": "Average hours of sleep per day.",
    "stress_level": "Self-reported stress level on the dataset's 1–10 scale.",
    "smoking_status": "Smoking status category recorded in the dataset.",
    "hypertension": "Turn on if the patient has a history of hypertension.",
    "diabetes": "Turn on if the patient has a diagnosis of diabetes.",
    "family_history": "Turn on if there is a family history of heart disease.",
    "previous_heart_event": "Turn on if the patient had a previous heart event.",
    "fasting_blood_sugar": "Turn on if fasting blood sugar is above 120 mg/dL.",
    "resting_bp": "Resting blood pressure in mmHg.",
    "cholesterol": "Total cholesterol measurement (mg/dL).",
    "avg_resting_hr": "Average resting heart rate in beats per minute.",
    "hrv_score": "Heart-rate variability score from the source dataset.",
    "max_heart_rate": "Maximum heart rate reached during the stress test (bpm).",
    "exercise_angina": "Turn on if exercise-induced angina was present.",
    "st_depression": "ST-segment depression measured during exercise.",
    "st_slope": "Slope category of the peak exercise ST segment.",
    "resting_ecg": "Resting electrocardiogram result category.",
}


@st.cache_resource
def load_model(path: str) -> dict:
    return joblib.load(path)


@st.cache_resource
def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


class HeartPredictor:
    def __init__(self, dataset_path: Path = DATA_PATH, model_path: Path = MODEL_PATH):
        self.dataset = load_dataset(str(dataset_path))
        self.artifact = load_model(str(model_path))
        self.preprocessor = self.artifact["preprocessor"]
        self.selected_features = self.artifact["selected_features"]
        self.models = self.artifact["models"]
        self.threshold = float(self.artifact["ensemble_threshold"])
        self.input_columns = [column for column in self.dataset.columns if column != TARGET]
        self.hidden_defaults = {
            column: self.dataset[column].mode(dropna=True).iloc[0]
            for column in HIDDEN_INPUTS
        }

        reference = self._clean_text(self.dataset[self.input_columns].copy())
        self.missing_rates = reference.isna().mean()
        initial_cat_cols = [
            column
            for column in reference.columns
            if not pd.api.types.is_numeric_dtype(reference[column])
            or reference[column].nunique() <= 6
        ]
        _, self.ordinal_columns = ordinal_map(reference, initial_cat_cols)
        self.cat_cols = [
            column for column in initial_cat_cols if column not in self.ordinal_columns
        ]

    @staticmethod
    def _clean_text(frame: pd.DataFrame) -> pd.DataFrame:
        for column in frame.columns:
            if not pd.api.types.is_numeric_dtype(frame[column]):
                values = frame[column].astype("string").str.strip().str.lower()
                frame[column] = values.where(~values.isin(MISSING_TEXT), pd.NA)
                frame[column] = frame[column].astype(object).where(
                    frame[column].notna(), np.nan
                )
        return frame

    def complete_patient(self, patient_dict: dict) -> dict:
        patient = self.hidden_defaults.copy()
        patient.update(patient_dict)
        return patient

    def transform_patient(self, patient_dict: dict) -> pd.DataFrame:
        frame = pd.DataFrame(
            [self.complete_patient(patient_dict)], columns=self.input_columns
        )
        frame = self._clean_text(frame)

        for column, order in self.ordinal_columns.items():
            mapping = {value: index for index, value in enumerate(order)}
            values = frame[column].astype("string").str.strip().str.lower()
            frame[column] = values.map(mapping)

        for column in self.cat_cols:
            if self.missing_rates[column] > 0.4:
                frame[column] = frame[column].fillna("Missing")
        frame = add_risk_features(frame)

        for column in self.cat_cols:
            frame[column] = (
                frame[column]
                .astype(object)
                .where(frame[column].notna(), np.nan)
            )
            if pd.api.types.is_numeric_dtype(self.dataset[column]):
                if pd.api.types.is_integer_dtype(self.dataset[column]):
                    frame[column] = frame[column].map(
                        lambda value: str(int(value))
                        if pd.notna(value)
                        else np.nan
                    )
                else:
                    frame[column] = frame[column].map(
                        lambda value: str(value) if pd.notna(value) else np.nan
                    )
            else:
                frame[column] = frame[column].astype(str).replace("nan", np.nan)

        transformed = self.preprocessor.transform(frame)
        names = [
            name.split("__")[-1]
            for name in self.preprocessor.get_feature_names_out()
        ]
        transformed = pd.DataFrame(transformed, columns=names, index=frame.index)
        absent = [name for name in self.selected_features if name not in transformed]
        if absent:
            raise ValueError(f"Preprocessor is missing selected model features: {absent}")
        return transformed.loc[:, self.selected_features]

    def predict(self, patient_dict: dict) -> tuple[str, float]:
        features = self.transform_patient(patient_dict)
        probabilities = [
            model.predict_proba(features)[:, 1][0] for model in self.models.values()
        ]
        probability = float(np.mean(probabilities))
        label = "High risk" if probability >= self.threshold else "Low risk"
        return label, probability


class ChartBuilder:
    def __init__(self, dataset: pd.DataFrame, artifact: dict):
        self.dataset = dataset
        self.artifact = artifact

    def patient_vs_groups(self, patient: dict) -> plt.Figure:
        numeric_columns = [
            column
            for column in self.dataset.select_dtypes(include="number").columns
            if column != TARGET
        ]
        data = self.dataset
        means = data.groupby(TARGET)[numeric_columns].mean()
        low = data[numeric_columns].min()
        span = data[numeric_columns].max() - low
        span = span.replace(0, 1)

        patient_values = pd.Series(patient)[numeric_columns]
        positions = np.arange(len(numeric_columns))
        height = 0.24
        figure, axis = plt.subplots(figsize=(11, max(6, len(numeric_columns) * 0.42)))
        axis.barh(
            positions - height,
            (means.loc[0] - low) / span,
            height,
            label="Healthy average",
            color="#4c956c",
        )
        axis.barh(
            positions,
            (means.loc[1] - low) / span,
            height,
            label="Disease average",
            color="#d95d39",
        )
        axis.barh(
            positions + height,
            (patient_values - low) / span,
            height,
            label="Patient",
            color="#3973ac",
        )
        axis.set_yticks(positions, numeric_columns)
        axis.set_xlim(0, 1)
        axis.set_xlabel("Feature value scaled to the dataset min/max")
        axis.set_title("Patient values vs healthy and disease-group averages")
        axis.invert_yaxis()
        axis.legend(loc="lower right")
        figure.tight_layout()
        return figure

    def probability(self, probability: float, threshold: float) -> plt.Figure:
        figure, axis = plt.subplots(figsize=(8, 1.8))
        axis.barh([0], [1], color="#e8edf2", height=0.36)
        axis.barh([0], [probability], color="#d95d39" if probability >= threshold else "#4c956c", height=0.36)
        axis.axvline(threshold, color="#222222", linestyle="--", linewidth=2)
        axis.text(threshold, 0.28, f"Threshold {threshold:.1%}", ha="center", va="bottom")
        axis.text(probability, 0, f"  {probability:.1%}", va="center", fontweight="bold")
        axis.set_xlim(0, 1)
        axis.set_yticks([])
        axis.set_xlabel("Predicted probability")
        axis.set_title("Ensemble probability")
        figure.tight_layout()
        return figure

    def feature_contributions(self, features: pd.DataFrame) -> plt.Figure:
        model = self.artifact["models"].get("XGBoost")
        if model is None:
            raise ValueError("The saved model bundle does not contain XGBoost.")
        values = shap.TreeExplainer(model).shap_values(features)
        if isinstance(values, list):
            values = values[1] if len(values) > 1 else values[0]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[0, :, 1] if values.shape[-1] > 1 else values[0, :, 0]
        else:
            values = values.reshape(-1, features.shape[1])[0]

        impacts = pd.Series(values, index=features.columns)
        selected = pd.concat(
            [
                impacts[impacts > 0].nlargest(5),
                impacts[impacts < 0].nsmallest(5),
            ]
        ).sort_values()
        figure, axis = plt.subplots(figsize=(9, max(3, len(selected) * 0.5)))
        colors = ["#d95d39" if value > 0 else "#3973ac" for value in selected]
        axis.barh(selected.index, selected.values, color=colors)
        axis.axvline(0, color="#333333", linewidth=0.8)
        axis.set_xlabel("SHAP contribution to the XGBoost model output")
        axis.set_title("Features raising or lowering this patient's risk score")
        figure.tight_layout()
        return figure


def _show_csv(path: Path, title: str) -> None:
    if path.exists():
        st.subheader(title)
        st.dataframe(pd.read_csv(path), width="stretch", hide_index=True)


def _show_figures(directory: Path) -> None:
    images = sorted(directory.glob("*.png"))
    if not images:
        st.info(f"No images found in {directory.relative_to(ROOT)}.")
        return
    columns = st.columns(2)
    for index, image in enumerate(images):
        with columns[index % 2]:
            st.image(
                str(image),
                caption=image.stem.replace("_", " ").title(),
                width="stretch",
            )


def main() -> None:
    st.set_page_config(page_title="Heart Disease Risk Prediction", page_icon="❤️", layout="wide")
    st.title("Heart Disease Risk Prediction")
    st.caption("Educational project, not medical advice.")

    predictor = HeartPredictor()
    charts = ChartBuilder(predictor.dataset, predictor.artifact)

    with st.sidebar:
        st.header("Patient information")
        with st.form("patient_form"):
            patient = {}
            for section, columns in INPUT_SECTIONS:
                st.markdown(f"**{section}**")
                for column in columns:
                    series = predictor.dataset[column]
                    label = INPUT_LABELS.get(
                        column, column.replace("_", " ").title()
                    )
                    help_text = INPUT_HELP[column]
                    if column in TOGGLE_INPUTS:
                        default = bool(series.mode(dropna=True).iloc[0])
                        patient[column] = st.toggle(
                            label,
                            value=default,
                            help=help_text,
                            key=f"patient_{column}",
                        )
                    elif pd.api.types.is_numeric_dtype(series):
                        minimum = float(series.min())
                        maximum = float(series.max())
                        default = float(series.median())
                        step = 1.0 if pd.api.types.is_integer_dtype(series) else 0.1
                        patient[column] = st.number_input(
                            label,
                            min_value=minimum,
                            max_value=maximum,
                            value=default,
                            step=step,
                            help=help_text,
                            key=f"patient_{column}",
                        )
                    else:
                        options = sorted(
                            series.dropna().astype(str).str.strip().str.lower().unique()
                        )
                        patient[column] = st.selectbox(
                            label,
                            options=options,
                            help=help_text,
                            key=f"patient_{column}",
                        )
            submitted = st.form_submit_button("Predict risk", type="primary")
        st.caption(
            "Inputs chosen by feature selection: 24 of 37 processed features kept; "
            "region, income, diet, alcohol and activity had no predictive value."
        )

    if submitted:
        st.session_state["patient"] = predictor.complete_patient(patient)
        st.session_state["result"] = predictor.predict(patient)

    predict_tab, performance_tab, about_tab = st.tabs(
        ["Predict", "Model performance", "About dataset"]
    )
    with predict_tab:
        if "result" not in st.session_state:
            st.info("Enter the patient information in the sidebar and select Predict risk.")
        else:
            patient_values = st.session_state["patient"]
            label, probability = st.session_state["result"]
            st.subheader(f"Prediction: {label}")
            st.pyplot(
                charts.probability(probability, predictor.threshold),
                width="stretch",
            )
            st.metric("Ensemble probability", f"{probability:.1%}")
            st.pyplot(
                charts.patient_vs_groups(patient_values),
                width="stretch",
            )
            feature_values = predictor.transform_patient(patient_values)
            st.pyplot(
                charts.feature_contributions(feature_values),
                width="stretch",
            )
        st.warning("Educational project, not medical advice.")

    with performance_tab:
        st.header("Model performance")
        _show_csv(ROOT / "test_results.csv", "Original model test results")
        _show_csv(ROOT / "optuna_test_results.csv", "Optuna model test results")
        _show_csv(ROOT / "before_vs_after.csv", "Before vs after feature selection and tuning")
        _show_csv(ROOT / "five_runs_results.csv", "Five-run stability results")
        st.subheader("Model figures")
        _show_figures(ROOT / "figures")
        st.subheader("Preprocessing figures")
        _show_figures(ROOT / "figures" / "preprocessing")

    with about_tab:
        st.header("About the dataset")
        st.markdown(
            "The original **Heart Disease Prediction Dataset 2026** by Mohan Krishna "
            "Thalla contains 100,000 records, 25 input features, and the "
            "`heart_disease` target."
        )
        st.markdown(
            "[Dataset source on Kaggle](https://www.kaggle.com/datasets/"
            "mohankrishnathalla/heart-disease-prediction-dataset-2026)"
        )
        counts = predictor.dataset[TARGET].value_counts().rename(
            index={0: "No heart disease", 1: "Heart disease"}
        )
        st.write("Target class counts")
        st.dataframe(counts.rename("Patients").to_frame(), width="stretch")
        st.write("Model inputs")
        st.write(", ".join(VISIBLE_INPUTS))
        st.warning("Educational project, not medical advice.")


if __name__ == "__main__":
    main()
