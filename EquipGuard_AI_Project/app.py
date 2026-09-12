import os
import json
import random
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from database import (
    create_database,
    save_prediction,
    get_predictions,
    clear_predictions
)


# ============================================================
# 1. PAGE SETUP
# ============================================================

st.set_page_config(
    page_title="EquipGuard AI",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ EquipGuard AI")
st.caption("Predictive Maintenance System for Industrial Equipment")


# ============================================================
# 2. PROJECT SETTINGS
# ============================================================

FEATURE_NAMES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

MODEL_PATH = "EquipGuard_AI_Project/models/predictive_maintenance_model.pkl"
THRESHOLD_PATH = "EquipGuard_AI_Project/models/final_threshold.pkl"
METRICS_PATH = "EquipGuard_AI_Project/models/metrics.json"

NORMAL_LIMIT = 0.30


# ============================================================
# 3. LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return {}

    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


model = load_model()
metrics = load_metrics()


if model is None:
    st.error(
        "Model files are missing. Please run train_model.py first."
    )
    st.stop()


if os.path.exists(THRESHOLD_PATH):
    threshold = float(joblib.load(THRESHOLD_PATH))
else:
    threshold = 0.45


# ============================================================
# 4. DATABASE AND SESSION STATE
# ============================================================

create_database()


if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


if "simulated_sensor_data" not in st.session_state:
    st.session_state.simulated_sensor_data = None


if "last_auto_run" not in st.session_state:
    st.session_state.last_auto_run = 0


# ============================================================
# 5. MODEL FUNCTIONS
# ============================================================

def get_failure_probability(input_data):
    probabilities = model.predict_proba(input_data)[0]

    classes = list(model.classes_)

    if 1 in classes:
        failure_index = classes.index(1)
        return float(probabilities[failure_index])

    return 0.0


def get_risk_level(probability):

    if probability >= threshold:
        return "HIGH"

    if probability >= NORMAL_LIMIT:
        return "MEDIUM"

    return "LOW"


def get_machine_status(probability):

    if probability >= threshold:
        return "FAILURE"

    if probability >= NORMAL_LIMIT:
        return "WARNING"

    return "NORMAL"


def get_health_score(probability):

    return max(
        0.0,
        100.0 - probability * 100.0
    )


def get_health_status(score):

    if score >= 80:
        return "HEALTHY"

    if score >= 50:
        return "WARNING"

    return "CRITICAL"


# ============================================================
# 6. MAINTENANCE RECOMMENDATION
# ============================================================

def get_recommendation(values, probability):

    actions = []

    if values["Tool wear [min]"] >= 180:
        actions.append(
            "Inspect or replace the cutting tool."
        )

    if values["Torque [Nm]"] >= 60:
        actions.append(
            "Check load, shaft and motor condition."
        )

    if values["Rotational speed [rpm]"] >= 2500:
        actions.append(
            "Inspect for excessive rotational speed."
        )

    if values["Process temperature [K]"] >= 320:
        actions.append(
            "Check cooling and process temperature."
        )

    if values["Air temperature [K]"] >= 320:
        actions.append(
            "Check ambient temperature and ventilation."
        )

    if actions:
        return " ".join(actions)

    if probability >= threshold:
        return (
            "Schedule immediate inspection and "
            "preventive maintenance."
        )

    if probability >= NORMAL_LIMIT:
        return (
            "Monitor the machine closely and "
            "plan preventive maintenance."
        )

    return (
        "Continue normal operation and routine monitoring."
    )


# ============================================================
# 7. CREATE PREDICTION
# ============================================================

def make_prediction(values, save_to_database=True):

    input_data = pd.DataFrame(
        [[values[name] for name in FEATURE_NAMES]],
        columns=FEATURE_NAMES
    )

    probability = get_failure_probability(input_data)

    risk = get_risk_level(probability)

    status = get_machine_status(probability)

    score = get_health_score(probability)

    health = get_health_status(score)

    recommendation = get_recommendation(
        values,
        probability
    )

    result = {
        **values,

        "failure_probability": probability,

        "threshold": threshold,

        "machine_status": status,

        "risk_level": risk,

        "health_score": score,

        "health_status": health,

        "recommendation": recommendation
    }

    if save_to_database:
        save_prediction(result)

    st.session_state.latest_result = result

    return result


# ============================================================
# 8. SENSOR GENERATOR
# ============================================================

def create_random_sensor_values():

    return {
        "Air temperature [K]": round(
            random.uniform(298, 323), 2
        ),

        "Process temperature [K]": round(
            random.uniform(308, 335), 2
        ),

        "Rotational speed [rpm]": round(
            random.uniform(1400, 3000), 0
        ),

        "Torque [Nm]": round(
            random.uniform(20, 80), 2
        ),

        "Tool wear [min]": round(
            random.uniform(10, 250), 0
        )
    }


def create_normal_sensor_values():

    return {
        "Air temperature [K]": round(
            random.uniform(298, 306), 2
        ),

        "Process temperature [K]": round(
            random.uniform(308, 316), 2
        ),

        "Rotational speed [rpm]": round(
            random.uniform(1400, 1950), 0
        ),

        "Torque [Nm]": round(
            random.uniform(20, 48), 2
        ),

        "Tool wear [min]": round(
            random.uniform(10, 150), 0
        )
    }


def create_warning_sensor_values():

    return {
        "Air temperature [K]": round(
            random.uniform(304, 316), 2
        ),

        "Process temperature [K]": round(
            random.uniform(314, 326), 2
        ),

        "Rotational speed [rpm]": round(
            random.uniform(1900, 2600), 0
        ),

        "Torque [Nm]": round(
            random.uniform(40, 65), 2
        ),

        "Tool wear [min]": round(
            random.uniform(120, 210), 0
        )
    }


def create_failure_sensor_values():

    return {
        "Air temperature [K]": round(
            random.uniform(312, 323), 2
        ),

        "Process temperature [K]": round(
            random.uniform(322, 338), 2
        ),

        "Rotational speed [rpm]": round(
            random.uniform(2300, 3200), 0
        ),

        "Torque [Nm]": round(
            random.uniform(58, 85), 2
        ),

        "Tool wear [min]": round(
            random.uniform(175, 280), 0
        )
    }


def candidate_probability(values):

    input_data = pd.DataFrame(
        [[values[name] for name in FEATURE_NAMES]],
        columns=FEATURE_NAMES
    )

    return get_failure_probability(input_data)


# ============================================================
# 9. MODEL-AWARE SENSOR GENERATION
# ============================================================

def generate_model_aware_sensor_data(scenario):

    candidates = []

    if scenario == "normal":

        for _ in range(60):
            candidates.append(
                create_normal_sensor_values()
            )

        valid = []

        for candidate in candidates:

            probability = candidate_probability(
                candidate
            )

            if probability < NORMAL_LIMIT:
                valid.append(
                    (abs(probability - 0.15), candidate)
                )

        if valid:
            valid.sort(key=lambda x: x[0])
            return valid[0][1]

        candidates.sort(
            key=lambda x: candidate_probability(x)
        )

        return candidates[0]

    if scenario == "warning":

        for _ in range(100):
            candidates.append(
                create_warning_sensor_values()
            )

        valid = []

        warning_middle = (
            NORMAL_LIMIT + threshold
        ) / 2

        for candidate in candidates:

            probability = candidate_probability(
                candidate
            )

            if (
                probability >= NORMAL_LIMIT
                and probability < threshold
            ):
                valid.append(
                    (
                        abs(
                            probability -
                            warning_middle
                        ),
                        candidate
                    )
                )

        if valid:
            valid.sort(key=lambda x: x[0])
            return valid[0][1]

        # If the first group does not contain a
        # warning candidate, use a wider search.

        candidates = []

        for _ in range(150):

            candidate = create_random_sensor_values()

            probability = candidate_probability(
                candidate
            )

            if (
                probability >= NORMAL_LIMIT
                and probability < threshold
            ):
                valid.append(
                    (
                        abs(
                            probability -
                            warning_middle
                        ),
                        candidate
                    )
                )

        if valid:
            valid.sort(key=lambda x: x[0])
            return valid[0][1]

        # Last fallback:
        # return the closest candidate to 37.5%.

        all_candidates = [
            create_random_sensor_values()
            for _ in range(60)
        ]

        all_candidates.sort(
            key=lambda x: abs(
                candidate_probability(x) -
                warning_middle
            )
        )

        return all_candidates[0]

    if scenario == "failure":

        for _ in range(80):
            candidates.append(
                create_failure_sensor_values()
            )

        valid = []

        target = min(
            0.75,
            threshold + 0.20
        )

        for candidate in candidates:

            probability = candidate_probability(
                candidate
            )

            if probability >= threshold:
                valid.append(
                    (
                        abs(probability - target),
                        candidate
                    )
                )

        if valid:
            valid.sort(key=lambda x: x[0])
            return valid[0][1]

        candidates.sort(
            key=lambda x: abs(
                candidate_probability(x) - target
            )
        )

        return candidates[0]

    return create_random_sensor_values()


# ============================================================
# 10. DISPLAY RESULT
# ============================================================

def display_result(result):

    probability = result["failure_probability"]

    score = result["health_score"]

    st.subheader("Current Machine Health")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Health Score",
        f"{score:.1f}/100"
    )

    c2.metric(
        "Failure Probability",
        f"{probability * 100:.2f}%"
    )

    c3.metric(
        "Decision Threshold",
        f"{threshold * 100:.2f}%"
    )

    c4.metric(
        "Risk Level",
        result["risk_level"]
    )

    st.progress(
        min(
            max(score / 100, 0.0),
            1.0
        )
    )

    if result["machine_status"] == "FAILURE":

        st.error(
            "🔴 MACHINE STATUS: FAILURE RISK"
        )

    elif result["machine_status"] == "WARNING":

        st.warning(
            "🟡 MACHINE STATUS: WARNING"
        )

    else:

        st.success(
            "🟢 MACHINE STATUS: NORMAL"
        )

    st.info(
        f"**Health Status:** "
        f"{result['health_status']}"
    )

    st.subheader(
        "Maintenance Recommendation"
    )

    st.write(
        result["recommendation"]
    )


# ============================================================
# 11. SIDEBAR
# ============================================================

st.sidebar.header("Model Information")

st.sidebar.write(
    "Model: Random Forest Classifier"
)

st.sidebar.write(
    f"Decision Threshold: {threshold:.2%}"
)

st.sidebar.header("Monitoring")

auto_monitor = st.sidebar.checkbox(
    "Auto monitoring",
    value=False
)

refresh_interval = st.sidebar.slider(
    "Refresh interval (seconds)",
    2,
    30,
    5
)


# ============================================================
# 12. INPUT MODE
# ============================================================

st.header("Machine Sensor Input")

input_mode = st.radio(
    "Select input mode",
    [
        "Manual Input",
        "Sensor Simulator"
    ],
    horizontal=True
)


# ============================================================
# 13. AUTO MONITORING
# ============================================================

if auto_monitor:

    if input_mode == "Sensor Simulator":

        st_autorefresh(
            interval=refresh_interval * 1000,
            key="equipguard_auto_monitor"
        )

    else:

        st.sidebar.warning(
            "Auto monitoring generates new "
            "sensor readings only in Sensor Simulator mode."
        )


# ============================================================
# 14. MANUAL INPUT
# ============================================================

if input_mode == "Manual Input":

    col1, col2 = st.columns(2)

    with col1:

        air_temp = st.number_input(
            "Air Temperature [K]",
            250.0,
            350.0,
            300.0,
            0.01
        )

        process_temp = st.number_input(
            "Process Temperature [K]",
            250.0,
            370.0,
            310.0,
            0.01
        )

        speed = st.number_input(
            "Rotational Speed [rpm]",
            500,
            5000,
            1800,
            1
        )

    with col2:

        torque = st.number_input(
            "Torque [Nm]",
            0.0,
            100.0,
            45.0,
            0.01
        )

        tool_wear = st.number_input(
            "Tool Wear [min]",
            0,
            300,
            100,
            1
        )

    values = {
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }

    if st.button(
        "Predict Machine Status",
        type="primary"
    ):

        result = make_prediction(values)

        display_result(result)


# ============================================================
# 15. SENSOR SIMULATOR
# ============================================================

else:

    scenario = st.selectbox(
        "Select sensor scenario",
        [
            "Random",
            "Normal",
            "Warning",
            "Failure Risk"
        ]
    )

    scenario_key = {
        "Random": "random",
        "Normal": "normal",
        "Warning": "warning",
        "Failure Risk": "failure"
    }[scenario]


    # --------------------------------------------------------
    # AUTO MONITORING MODE
    # --------------------------------------------------------

    if auto_monitor:

        sensor_values = (
            generate_model_aware_sensor_data(
                scenario_key
            )
        )

        st.session_state.simulated_sensor_data = (
            sensor_values
        )

        result = make_prediction(
            sensor_values,
            save_to_database=True
        )

        st.success(
            "🟢 Auto monitoring is active"
        )

        st.caption(
            f"New sensor reading generated every "
            f"{refresh_interval} seconds."
        )

        st.write(
            "### Current Sensor Reading"
        )

        st.dataframe(
            pd.DataFrame([sensor_values]),
            use_container_width=True,
            hide_index=True
        )

        display_result(result)


    # --------------------------------------------------------
    # MANUAL SIMULATOR MODE
    # --------------------------------------------------------

    else:

        if st.button(
            "Generate Sensor Reading",
            type="primary"
        ):

            sensor_values = (
                generate_model_aware_sensor_data(
                    scenario_key
                )
            )

            st.session_state.simulated_sensor_data = (
                sensor_values
            )

            st.write(
                "### Generated Sensor Values"
            )

            st.dataframe(
                pd.DataFrame([sensor_values]),
                use_container_width=True,
                hide_index=True
            )

            result = make_prediction(
                sensor_values
            )

            display_result(result)

        elif (
            st.session_state.simulated_sensor_data
            is not None
        ):

            sensor_values = (
                st.session_state.simulated_sensor_data
            )

            st.write(
                "### Latest Generated Sensor Values"
            )

            st.dataframe(
                pd.DataFrame([sensor_values]),
                use_container_width=True,
                hide_index=True
            )


# ============================================================
# 16. EVALUATION RESULTS
# ============================================================

if metrics:

    st.header("Model Evaluation")

    evaluation = metrics.get(
        "evaluation",
        {}
    )

    if evaluation:

        cols = st.columns(6)

        names = [
            ("Accuracy", "accuracy"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1 Score", "f1"),
            ("ROC-AUC", "roc_auc"),
            ("PR-AUC", "pr_auc")
        ]

        for col, (label, key) in zip(
            cols,
            names
        ):

            col.metric(
                label,
                f"{evaluation.get(key, 0) * 100:.2f}%"
            )

    importance = metrics.get(
        "feature_importance",
        {}
    )

    if importance:

        st.subheader(
            "Feature Importance"
        )

        importance_df = pd.DataFrame(
            list(importance.items()),
            columns=[
                "Feature",
                "Importance"
            ]
        ).sort_values(
            "Importance",
            ascending=False
        )

        st.bar_chart(
            importance_df.set_index("Feature")
        )


# ============================================================
# 17. PREDICTION HISTORY
# ============================================================

st.header("Prediction History")

history = get_predictions()

if history:

    history_df = pd.DataFrame(history)

    st.metric(
        "Total Predictions",
        len(history)
    )

    columns_to_show = [
        "timestamp",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "failure_probability",
        "risk_level",
        "machine_status",
        "health_score",
        "recommendation"
    ]

    available_columns = [
        c for c in columns_to_show
        if c in history_df.columns
    ]

    st.dataframe(
        history_df[available_columns],
        use_container_width=True,
        hide_index=True
    )

    if st.button(
        "Clear Prediction History"
    ):

        clear_predictions()

        st.session_state.latest_result = None

        st.rerun()

else:

    st.info(
        "No predictions have been recorded yet."
    )


# ============================================================
# 18. FOOTER
# ============================================================

st.caption(
    "EquipGuard AI | Predictive Maintenance Internship Project"
)