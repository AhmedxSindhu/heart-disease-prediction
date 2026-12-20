from __future__ import annotations

from io import BytesIO
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from matplotlib.patches import Rectangle
from scipy.ndimage import maximum_filter

from heart_transformers import add_risk_features, ordinal_map


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "heart_disease_prediction_2026.csv"
MODEL_PATH = ROOT / "heart_model_optuna.joblib"
TARGET = "heart_disease"
HEALTHY_COLOR = "#2EA043"
DISEASE_COLOR = "#E5484D"
TEXT_COLOR = "#C9D1D9"
GRID_COLOR = "#30363D"
BACKGROUND_COLOR = "#161B22"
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

plt.rcParams.update(
    {
        "figure.facecolor": "none",
        "axes.facecolor": BACKGROUND_COLOR,
        "text.color": TEXT_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "axes.edgecolor": GRID_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "grid.color": GRID_COLOR,
        "grid.alpha": 0.65,
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.facecolor": BACKGROUND_COLOR,
        "legend.edgecolor": GRID_COLOR,
    }
)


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

    @staticmethod
    def _style_axes(axis: plt.Axes) -> None:
        axis.set_facecolor(BACKGROUND_COLOR)
        axis.add_patch(
            Rectangle(
                (0, 0),
                1,
                1,
                transform=axis.transAxes,
                facecolor=BACKGROUND_COLOR,
                edgecolor="none",
                zorder=-1,
            )
        )

    def patient_vs_groups(self, patient: dict) -> plt.Figure:
        numeric_columns = [
            column
            for column in VISIBLE_INPUTS
            if column in self.dataset
            and pd.api.types.is_numeric_dtype(self.dataset[column])
        ]
        data = self.dataset
        means = data.groupby(TARGET)[numeric_columns].mean()
        low = data[numeric_columns].min()
        span = data[numeric_columns].max() - low
        span = span.replace(0, 1)

        patient_values = pd.Series(patient)[numeric_columns]
        positions = np.arange(len(numeric_columns))
        height = 0.24
        figure, axis = plt.subplots(figsize=(8, max(6, len(numeric_columns) * 0.42)))
        figure.patch.set_alpha(0)
        self._style_axes(axis)
        axis.barh(
            positions - height,
            (means.loc[0] - low) / span,
            height,
            label="Healthy average",
            color=HEALTHY_COLOR,
        )
        axis.barh(
            positions,
            (means.loc[1] - low) / span,
            height,
            label="Disease average",
            color=DISEASE_COLOR,
        )
        axis.barh(
            positions + height,
            (patient_values - low) / span,
            height,
            label="Patient",
            color="#58A6FF",
        )
        binary_zero_positions = [
            position
            for position, column in enumerate(numeric_columns)
            if set(self.dataset[column].dropna().unique()).issubset({0, 1})
            and patient_values[column] == 0
        ]
        if binary_zero_positions:
            axis.scatter(
                np.zeros(len(binary_zero_positions)),
                np.asarray(binary_zero_positions) + height,
                color="#58A6FF",
                s=30,
                zorder=5,
            )
            for position in binary_zero_positions:
                axis.text(
                    0.025,
                    position + height,
                    "No",
                    color="#58A6FF",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                )
        axis.set_yticks(positions, [_feature_label(column) for column in numeric_columns])
        axis.set_xlim(-0.04, 1)
        axis.set_xlabel("Feature value scaled to the dataset min/max")
        axis.grid(axis="x")
        axis.invert_yaxis()
        axis.legend(loc="lower right")
        figure.tight_layout()
        return figure

    def probability(self, probability: float, threshold: float) -> plt.Figure:
        figure, axis = plt.subplots(figsize=(9, 1.8))
        figure.patch.set_alpha(0)
        self._style_axes(axis)
        axis.barh([0.45], [1], color="#30363D", height=0.34, zorder=1)
        fill_color = DISEASE_COLOR if probability >= threshold else HEALTHY_COLOR
        axis.barh([0.45], [probability], color=fill_color, height=0.34, zorder=2)
        axis.vlines(
            threshold,
            0.18,
            0.72,
            color=TEXT_COLOR,
            linestyle="--",
            linewidth=1.5,
            zorder=3,
        )
        threshold_alignment = "left" if threshold < 0.12 else "right" if threshold > 0.88 else "center"
        axis.set_xlim(0, 1)
        axis.set_ylim(-0.45, 0.9)
        axis.set_yticks([])
        axis.set_xticks(np.linspace(0, 1, 5), [f"{value:.0%}" for value in np.linspace(0, 1, 5)])
        axis.text(
            threshold,
            0.04,
            f"Threshold {threshold:.1%}",
            ha=threshold_alignment,
            va="top",
            color=TEXT_COLOR,
            fontsize=9,
        )
        axis.grid(axis="x")
        axis.set_axisbelow(True)
        axis.spines["left"].set_visible(False)
        axis.spines["bottom"].set_visible(False)
        figure.tight_layout()
        return figure

    def feature_contributions(
        self, features: pd.DataFrame, patient: dict
    ) -> plt.Figure:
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
        figure, axis = plt.subplots(figsize=(8, max(3, len(selected) * 0.5)))
        figure.patch.set_alpha(0)
        self._style_axes(axis)
        colors = [DISEASE_COLOR if value > 0 else HEALTHY_COLOR for value in selected]
        labels = [
            _patient_feature_label(name, patient) for name in selected.index
        ]
        axis.barh(labels, selected.values, color=colors)
        axis.axvline(0, color=TEXT_COLOR, linewidth=0.8)
        axis.set_xlabel("Impact on model output")
        axis.set_title("Top factors")
        axis.grid(axis="x")
        axis.set_axisbelow(True)
        figure.tight_layout()
        return figure


def _feature_label(name: str) -> str:
    labels = {
        "avg_resting_hr": "Resting heart rate",
        "bmi": "BMI",
        "age_x_chol": "Age-cholesterol interaction",
        "age_x_systolic": "Age-systolic interaction",
        "autonomic_stress": "Autonomic stress",
        "diabetes_1": "Diabetes",
        "exercise_angina_1": "Exercise angina",
        "family_history_1": "Family history",
        "fasting_blood_sugar_1": "Fasting glucose high",
        "hrv_score": "HRV score",
        "hr_reserve_pct": "Heart rate reserve",
        "max_heart_rate": "Max heart rate",
        "resting_ecg": "Resting ECG",
        "resting_ecg_left ventricular hypertrophy": "ECG: LV hypertrophy",
        "resting_ecg_normal": "ECG: normal",
        "resting_bp": "Resting BP",
        "risk_factor_count": "Risk factors",
        "sex": "Sex",
        "sex_male": "Sex: male",
        "smoking_status_current": "Smoking: current",
        "st_burden": "ST burden",
        "st_depression": "ST depression",
        "st_slope": "ST slope",
        "hypertension_1": "Hypertension",
        "diabetes": "Diabetes",
        "family_history": "Family history",
        "previous_heart_event": "Previous heart event",
        "previous_heart_event_1": "Previous heart event",
    }
    return labels.get(name, name.replace("_", " ").capitalize())


def _patient_feature_label(name: str, patient: dict) -> str:
    input_name = next(
        (
            column
            for column in VISIBLE_INPUTS
            if name == column or name.startswith(f"{column}_")
        ),
        None,
    )
    if input_name is not None:
        value = patient[input_name]
        label = _feature_label(input_name)
        if input_name in TOGGLE_INPUTS:
            value = "Yes" if bool(value) else "No"
        elif input_name == "sex":
            value = str(value).strip().capitalize()
        elif isinstance(value, str):
            value = value.strip().lower()
        elif isinstance(value, (int, float, np.number)):
            value = f"{value:g}"
        return f"{label} = {value}"

    derived_values = {
        "age_x_chol": float(patient["age"]) * float(patient["cholesterol"]) / 1000,
        "age_x_systolic": float(patient["age"]) * float(patient["resting_bp"]) / 100,
        "autonomic_stress": float(patient["avg_resting_hr"])
        / max(float(patient["hrv_score"]), 1),
        "hr_reserve_pct": float(patient["max_heart_rate"])
        / max(220 - float(patient["age"]), 100),
        "st_burden": float(patient["st_depression"])
        * (
            {
                "upsloping": 0,
                "flat": 1,
                "downsloping": 2,
            }[str(patient["st_slope"]).lower()]
            + 1
        ),
        "risk_factor_count": sum(
            str(patient[column]).strip().lower()
            in {"1", "1.0", "yes", "true", "current", "2", "2.0"}
            for column in (
                "hypertension",
                "diabetes",
                "family_history",
                "previous_heart_event",
                "exercise_angina",
                "fasting_blood_sugar",
            )
        )
        + (str(patient["smoking_status"]).strip().lower() == "current"),
    }
    if name in derived_values:
        return f"{_feature_label(name)} = {derived_values[name]:.3g}"
    return _feature_label(name)


def _show_chart(figure: plt.Figure) -> None:
    image = BytesIO()
    figure.savefig(image, format="png", transparent=True, bbox_inches="tight", dpi=200)
    image.seek(0)
    st.image(image, width="stretch")
    plt.close(figure)


@st.cache_data
def _dark_figure_image(path: str, modified_time: float) -> bytes:
    image = plt.imread(path)
    if image.ndim != 3 or image.shape[-1] < 3:
        raise ValueError(f"Expected an RGB chart image at {path}.")

    pixels = image[..., :3].copy()
    chroma = pixels.max(axis=2) - pixels.min(axis=2)
    brightness = pixels.mean(axis=2)
    neutral = chroma < 0.08
    colored_nearby = maximum_filter((chroma > 0.12).astype(np.uint8), size=7) > 0
    light = neutral & (brightness > 0.93)
    background = light & ~colored_nearby
    annotation = light & colored_nearby
    gridlines = neutral & (brightness > 0.55) & ~light
    dark_text = neutral & (brightness < 0.35)

    pixels[background] = np.array([22, 27, 34]) / 255
    pixels[annotation] = np.array([201, 209, 217]) / 255
    pixels[gridlines] = np.array([48, 54, 61]) / 255
    pixels[dark_text] = np.array([201, 209, 217]) / 255
    image[..., :3] = pixels

    output = BytesIO()
    plt.imsave(output, image, format="png")
    return output.getvalue()


def _show_figures(directory: Path) -> None:
    images = sorted(directory.glob("*.png"))
    if not images:
        st.info(f"No images found in {directory.relative_to(ROOT)}.")
        return
    columns = st.columns(2)
    for index, image in enumerate(images):
        with columns[index % 2]:
            dark_image = _dark_figure_image(
                str(image), image.stat().st_mtime
            )
            st.image(
                dark_image,
                caption=image.stem.replace("_", " ").title(),
                width="stretch",
            )


def main() -> None:
    st.set_page_config(layout="wide", page_title="Heart Disease Risk", page_icon="❤️")
    st.title("Heart Disease Risk")
    st.caption("An educational tool for exploring model-estimated heart disease risk.")

    predictor = HeartPredictor()
    charts = ChartBuilder(predictor.dataset, predictor.artifact)

    with st.sidebar:
        st.header("Patient information")
        with st.form("patient_form"):
            patient = {}
            for section, columns in INPUT_SECTIONS:
                with st.expander(section, expanded=section == "Basic"):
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
            submitted = st.form_submit_button(
                "Predict risk", type="primary", width="stretch"
            )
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
            st.info("Fill in the patient details and press Predict.")
        else:
            patient_values = st.session_state["patient"]
            label, probability = st.session_state["result"]
            risk_color = DISEASE_COLOR if label == "High risk" else HEALTHY_COLOR
            risk_icon = "🔴" if label == "High risk" else "🟢"
            with st.container(border=True):
                result_columns = st.columns([1.3, 1])
                with result_columns[0]:
                    st.markdown(
                        f"<div style='font-size:2rem'>{risk_icon}</div>"
                        f"<h2 style='color:{risk_color}; margin:0'>{label}</h2>",
                        unsafe_allow_html=True,
                    )
                    st.write(
                        "The model estimates a "
                        f"{probability:.0%} probability of heart disease for this profile."
                    )
                with result_columns[1]:
                    st.metric("Estimated probability", f"{probability:.1%}")
                    st.caption(f"Decision threshold: {predictor.threshold:.1%}")
                _show_chart(charts.probability(probability, predictor.threshold))
            st.caption(
                    f"Threshold {predictor.threshold:.1%} was tuned on validation data "
                    "to maximise F1, so profiles above "
                    f"{predictor.threshold:.1%} are flagged as high risk "
                    "(screening favours catching more cases)."
            )

            patient_column, factors_column = st.columns(2)
            with patient_column:
                st.subheader("Patient vs averages")
                _show_chart(charts.patient_vs_groups(patient_values))
            with factors_column:
                st.subheader("What drove this prediction")
                feature_values = predictor.transform_patient(patient_values)
                st.markdown(
                    f"<span style='color:{DISEASE_COLOR}'>●</span> raises risk"
                    "&nbsp;&nbsp; "
                    f"<span style='color:{HEALTHY_COLOR}'>●</span> lowers risk",
                    unsafe_allow_html=True,
                )
                _show_chart(
                    charts.feature_contributions(feature_values, patient_values)
                )
                st.caption(
                    "Explanation from the XGBoost model in the ensemble (SHAP)."
                )

    with performance_tab:
        st.header("Model performance")
        results = pd.read_csv(ROOT / "optuna_test_results.csv")
        ensemble = results.loc[results["model"].eq("Ensemble (Optuna)")]
        if ensemble.empty:
            raise ValueError("optuna_test_results.csv is missing the Ensemble (Optuna) row.")
        metrics = ensemble.iloc[0]
        metric_columns = st.columns(4)
        for column, title, metric in zip(
            metric_columns,
            ("Test F1", "ROC-AUC", "Accuracy", "Recall"),
            ("F1", "ROC-AUC", "accuracy", "recall"),
        ):
            with column:
                st.metric(title, f"{metrics[metric]:.3f}")
        st.subheader("Model figures")
        _show_figures(ROOT / "figures")
        with st.expander("Preprocessing figures"):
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
        st.write("Class balance")
        for label, count in counts.items():
            st.write(f"- **{label}:** {count:,} ({count / len(predictor.dataset):.1%})")
        st.subheader("Preprocessing steps")
        steps = (
            "Standardize text values and treat common placeholders as missing; remove rows with a missing target.",
            "Remove duplicate records and identifier-like columns.",
            "Mark out-of-range numeric values and impossible blood-pressure combinations as missing.",
            "Map recognized ordered categories to ordinal values.",
            "Create clinically meaningful risk features when their source columns are available.",
            "Split the data into stratified training, validation, and test partitions.",
            "Fit imputation, outlier capping, scaling, and one-hot encoding on training data only.",
        )
        st.markdown(
            "\n".join(f"{index}. {step}" for index, step in enumerate(steps, start=1))
        )

    st.divider()
    footer_columns = st.columns([1, 1])
    with footer_columns[0]:
        st.caption("Educational project — not medical advice")
    with footer_columns[1]:
        st.markdown("[GitHub](https://github.com/AhmedxSindhu/heart-disease-prediction)")


if __name__ == "__main__":
    main()
