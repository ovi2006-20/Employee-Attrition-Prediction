"""
ATTRISENSE AI - Employee Intelligence Platform
==============================================

Flask application that serves:

    /                 -> Dashboard (workforce + model overview)
    /prediction       -> 4-step assessment wizard
    /predict   [POST] -> JSON API: runs the trained model, returns a result id
    /result/<id>      -> Result page for one assessment

The machine learning model is NOT trained here. It is loaded from the
existing file `attrition_model.pkl`, which contains a scikit-learn
Pipeline:

    Pipeline(
        preprocessor = ColumnTransformer(
            num -> StandardScaler   (23 numeric columns)
            cat -> OneHotEncoder    (7 categorical columns)
        ),
        classifier   = LogisticRegression(class_weight="balanced")
    )

Requires scikit-learn 1.6.1 (the version the pickle was created with).
"""

from collections import OrderedDict, deque
from datetime import datetime
import math
import os
import uuid

from flask import Flask, jsonify, redirect, render_template, request, url_for
import joblib
import numpy as np
import pandas as pd


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------
# MODEL LOADING  (unchanged behaviour - the pickle is the source of truth)
# --------------------------------------------------------------------

MODEL_PATH = os.path.join(BASE_DIR, "attrition_model.pkl")

model = joblib.load(MODEL_PATH)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Classification threshold (unchanged)
THRESHOLD = 0.40

# Risk bands (unchanged)
HIGH_RISK_CUTOFF = 0.70
MEDIUM_RISK_CUTOFF = 0.40


# --------------------------------------------------------------------
# FEATURE DEFINITIONS
#
# The lists below are READ FROM THE PIPELINE, not hardcoded, so they can
# never drift away from what the trained model actually expects.
# --------------------------------------------------------------------

NUMERIC_FEATURES = list(preprocessor.transformers_[0][2])
CATEGORICAL_FEATURES = list(preprocessor.transformers_[1][2])

# Allowed values for every categorical column, straight from the encoder.
CATEGORY_OPTIONS = {
    column: list(values)
    for column, values in zip(
        CATEGORICAL_FEATURES,
        preprocessor.named_transformers_["cat"].categories_,
    )
}

# Sensible input ranges for the numeric fields. These are only used for
# validation / friendly error messages - they do not change the model.
NUMERIC_RANGES = {
    "Age": (18, 70),
    "DailyRate": (0, 2000),
    "DistanceFromHome": (0, 100),
    "Education": (1, 5),
    "EnvironmentSatisfaction": (1, 4),
    "HourlyRate": (0, 200),
    "JobInvolvement": (1, 4),
    "JobLevel": (1, 5),
    "JobSatisfaction": (1, 4),
    "MonthlyIncome": (0, 100000),
    "MonthlyRate": (0, 100000),
    "NumCompaniesWorked": (0, 20),
    "PercentSalaryHike": (0, 100),
    "PerformanceRating": (1, 4),
    "RelationshipSatisfaction": (1, 4),
    "StockOptionLevel": (0, 3),
    "TotalWorkingYears": (0, 50),
    "TrainingTimesLastYear": (0, 10),
    "WorkLifeBalance": (1, 4),
    "YearsAtCompany": (0, 50),
    "YearsInCurrentRole": (0, 50),
    "YearsSinceLastPromotion": (0, 50),
    "YearsWithCurrManager": (0, 50),
}


# --------------------------------------------------------------------
# HUMAN-READABLE FEATURE NAMES
# --------------------------------------------------------------------

NUMERIC_LABELS = {
    "Age": "Age",
    "DailyRate": "Daily Rate",
    "DistanceFromHome": "Distance From Home",
    "Education": "Education Level",
    "EnvironmentSatisfaction": "Environment Satisfaction",
    "HourlyRate": "Hourly Rate",
    "JobInvolvement": "Job Involvement",
    "JobLevel": "Job Level",
    "JobSatisfaction": "Job Satisfaction",
    "MonthlyIncome": "Monthly Income",
    "MonthlyRate": "Monthly Rate",
    "NumCompaniesWorked": "Number of Companies Worked",
    "PercentSalaryHike": "Salary Hike Percentage",
    "PerformanceRating": "Performance Rating",
    "RelationshipSatisfaction": "Relationship Satisfaction",
    "StockOptionLevel": "Stock Option Level",
    "TotalWorkingYears": "Total Working Years",
    "TrainingTimesLastYear": "Training Times Last Year",
    "WorkLifeBalance": "Work-Life Balance",
    "YearsAtCompany": "Years at Company",
    "YearsInCurrentRole": "Years in Current Role",
    "YearsSinceLastPromotion": "Years Since Last Promotion",
    "YearsWithCurrManager": "Years With Current Manager",
}

CATEGORICAL_LABELS = {
    "BusinessTravel": "Business Travel",
    "Department": "Department",
    "EducationField": "Education Field",
    "Gender": "Gender",
    "JobRole": "Job Role",
    "MaritalStatus": "Marital Status",
    "OverTime": "Overtime",
}

# Raw category values that read better with a space instead of "_".
VALUE_LABELS = {
    "Non-Travel": "No travel",
    "Travel_Rarely": "Travels rarely",
    "Travel_Frequently": "Travels frequently",
}


def make_readable_feature(encoded_name):
    """
    Turn a transformed feature name from the pipeline
    ("num__MonthlyIncome" / "cat__OverTime_Yes") into a label a human
    can read ("Monthly Income" / "Overtime: Yes").
    """

    if encoded_name.startswith("num__"):
        column = encoded_name[len("num__"):]
        return NUMERIC_LABELS.get(column, column)

    if encoded_name.startswith("cat__"):
        remainder = encoded_name[len("cat__"):]

        # Split on the categorical column that this feature belongs to.
        for column in CATEGORICAL_FEATURES:
            prefix = column + "_"

            if remainder.startswith(prefix):
                value = remainder[len(prefix):]

                return "{}: {}".format(
                    CATEGORICAL_LABELS.get(column, column),
                    VALUE_LABELS.get(value, value),
                )

        return remainder

    return encoded_name


# Transformed feature names + coefficients (used for explanations).
ENCODED_FEATURE_NAMES = list(preprocessor.get_feature_names_out())
COEFFICIENTS = classifier.coef_[0]


# --------------------------------------------------------------------
# MODEL CARD  (everything here is read from the trained pipeline)
# --------------------------------------------------------------------

def build_model_card():
    """Facts about the trained model, read directly from the pickle."""

    scaler = preprocessor.named_transformers_["num"]

    return {
        "algorithm": type(classifier).__name__,
        "class_weight": str(classifier.class_weight),
        "max_iter": int(classifier.max_iter),
        "random_state": classifier.random_state,
        "training_rows": int(scaler.n_samples_seen_),
        "input_features": len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
        "numeric_features": len(NUMERIC_FEATURES),
        "categorical_features": len(CATEGORICAL_FEATURES),
        "encoded_features": len(ENCODED_FEATURE_NAMES),
        "intercept": round(float(classifier.intercept_[0]), 4),
        "threshold": THRESHOLD,
    }


MODEL_CARD = build_model_card()


def build_global_signals(limit=10):
    """
    The strongest coefficients in the trained Logistic Regression.

    These describe the MODEL, not any individual employee: a positive
    coefficient pushes the predicted probability up, a negative one
    pushes it down. Nothing here is invented.
    """

    signals = []

    for name, coefficient in zip(ENCODED_FEATURE_NAMES, COEFFICIENTS):
        signals.append({
            "feature": make_readable_feature(name),
            "coefficient": round(float(coefficient), 4),
            "direction": "increases" if coefficient > 0 else "reduces",
            "magnitude": abs(float(coefficient)),
        })

    signals.sort(key=lambda item: item["magnitude"], reverse=True)

    top = signals[:limit]

    # Bar widths are relative to the strongest coefficient shown.
    largest = max((item["magnitude"] for item in top), default=1.0) or 1.0

    for item in top:
        item["width"] = round(item["magnitude"] / largest * 100, 1)

    return top


GLOBAL_SIGNALS = build_global_signals()


def build_training_profile():
    """
    Average values the StandardScaler learned during training.

    These are genuine statistics of the training data stored inside the
    pipeline - they are clearly labelled as training-set averages in the
    UI, never as live company data.
    """

    scaler = preprocessor.named_transformers_["num"]

    wanted = [
        "Age",
        "MonthlyIncome",
        "YearsAtCompany",
        "TotalWorkingYears",
        "JobSatisfaction",
        "WorkLifeBalance",
        "DistanceFromHome",
        "TrainingTimesLastYear",
    ]

    means = dict(zip(NUMERIC_FEATURES, scaler.mean_))

    profile = []

    for column in wanted:
        value = float(means[column])

        if column == "MonthlyIncome":
            display = "{:,.0f}".format(value)
        else:
            display = "{:.1f}".format(value)

        profile.append({
            "label": NUMERIC_LABELS.get(column, column),
            "value": display,
        })

    return profile


TRAINING_PROFILE = build_training_profile()


def build_sample_profile():
    """
    A starting profile for the "Fill with training averages" button.

    Numeric values are the scaler's learned training means, rounded to
    whole numbers so they fit the form controls. Categorical values are
    simply common options - they are a convenience for demos and
    testing, never presented as a real employee.
    """

    scaler = preprocessor.named_transformers_["num"]

    means = dict(zip(NUMERIC_FEATURES, scaler.mean_))

    sample = {
        column: int(round(float(value)))
        for column, value in means.items()
    }

    # Keep every value inside the validation range of its field.
    for column, value in sample.items():
        low, high = NUMERIC_RANGES.get(column, (None, None))

        if low is not None:
            sample[column] = int(min(max(value, low), high))

    sample.update({
        "BusinessTravel": "Travel_Rarely",
        "Department": "Research & Development",
        "EducationField": "Life Sciences",
        "Gender": "Male",
        "JobRole": "Research Scientist",
        "MaritalStatus": "Married",
        "OverTime": "No",
    })

    return sample


SAMPLE_PROFILE = build_sample_profile()


# --------------------------------------------------------------------
# OPTIONAL DATASET ANALYTICS
#
# If the original HR dataset CSV is placed next to app.py, the dashboard
# calculates real statistics from it. If it is missing, the dashboard
# says so instead of showing invented numbers.
# --------------------------------------------------------------------

DATASET_CANDIDATES = [
    "WA_Fn-UseC_-HR-Employee-Attrition.csv",
    "HR-Employee-Attrition.csv",
    "attrition.csv",
    "dataset.csv",
]


def find_dataset_path():
    for name in DATASET_CANDIDATES:
        path = os.path.join(BASE_DIR, name)

        if os.path.exists(path):
            return path

    return None


def percentage(count, total):
    if not total:
        return 0.0

    return round(count / total * 100, 1)


def build_dataset_insights():
    """
    Calculate dashboard statistics from the real dataset when available.

    Returns None when no dataset file is present - the template then
    shows a clearly worded "dataset not loaded" state.
    """

    path = find_dataset_path()

    if path is None:
        return None

    try:
        frame = pd.read_csv(path)
    except Exception:
        return None

    total = len(frame)

    if total == 0:
        return None

    insights = {
        "source_file": os.path.basename(path),
        "total_employees": total,
    }

    # Historical attrition (only if the label column exists).
    if "Attrition" in frame.columns:
        left = int((frame["Attrition"].astype(str).str.strip() == "Yes").sum())

        insights["employees_left"] = left
        insights["employees_stayed"] = total - left
        insights["attrition_rate"] = percentage(left, total)

    # Distribution helper for categorical columns.
    def distribution(column):
        if column not in frame.columns:
            return []

        counts = frame[column].value_counts()

        return [
            {
                "label": VALUE_LABELS.get(str(index), str(index)),
                "count": int(value),
                "percent": percentage(int(value), total),
            }
            for index, value in counts.items()
        ]

    insights["departments"] = distribution("Department")
    insights["overtime"] = distribution("OverTime")
    insights["business_travel"] = distribution("BusinessTravel")

    # Score the whole dataset with the trained model to get a real
    # risk distribution using the same threshold as the app.
    required = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    if all(column in frame.columns for column in required):
        probabilities = model.predict_proba(frame[required])[:, 1]

        high = int((probabilities >= HIGH_RISK_CUTOFF).sum())
        medium = int(
            ((probabilities >= MEDIUM_RISK_CUTOFF)
             & (probabilities < HIGH_RISK_CUTOFF)).sum()
        )
        low = total - high - medium

        insights["risk_distribution"] = [
            {
                "level": "High",
                "count": high,
                "percent": percentage(high, total),
            },
            {
                "level": "Medium",
                "count": medium,
                "percent": percentage(medium, total),
            },
            {
                "level": "Low",
                "count": low,
                "percent": percentage(low, total),
            },
        ]

        insights["flagged_at_risk"] = high + medium
        insights["flagged_percent"] = percentage(high + medium, total)

    return insights


DATASET_INSIGHTS = build_dataset_insights()


# --------------------------------------------------------------------
# IN-MEMORY RESULT STORE
#
# Results are kept in memory so the result page can be opened with a
# clean URL (/result/<id>) instead of pushing a large payload through
# the browser. This resets when Flask restarts, which is fine for a
# demo application and avoids adding a database.
# --------------------------------------------------------------------

MAX_STORED_RESULTS = 50

RESULTS = OrderedDict()
RECENT_ASSESSMENTS = deque(maxlen=5)


def store_result(result):
    RESULTS[result["id"]] = result

    while len(RESULTS) > MAX_STORED_RESULTS:
        RESULTS.popitem(last=False)

    RECENT_ASSESSMENTS.appendleft({
        "id": result["id"],
        "job_role": result["employee"]["JobRole"],
        "department": result["employee"]["Department"],
        "probability_percentage": result["probability_percentage"],
        "risk_level": result["risk_level"],
        "created_at": result["created_at"],
    })


# --------------------------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------------------------

class ValidationError(Exception):
    """Raised when submitted employee data cannot be used by the model."""

    def __init__(self, message, field=None):
        super().__init__(message)

        self.message = message
        self.field = field


def clean_employee_data(payload):
    """
    Validate the submitted payload and return a dictionary that matches
    exactly what the trained pipeline expects.

    Raises ValidationError with a friendly message when something is
    missing or out of range.
    """

    if not isinstance(payload, dict):
        raise ValidationError("No employee data was received.")

    cleaned = {}

    # ---- numeric fields ----
    for column in NUMERIC_FEATURES:
        raw = payload.get(column)

        if raw is None or (isinstance(raw, str) and raw.strip() == ""):
            raise ValidationError(
                "{} is required.".format(NUMERIC_LABELS.get(column, column)),
                column,
            )

        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValidationError(
                "{} must be a number.".format(
                    NUMERIC_LABELS.get(column, column)
                ),
                column,
            )

        if math.isnan(value) or math.isinf(value):
            raise ValidationError(
                "{} must be a valid number.".format(
                    NUMERIC_LABELS.get(column, column)
                ),
                column,
            )

        low, high = NUMERIC_RANGES.get(column, (None, None))

        if low is not None and not (low <= value <= high):
            raise ValidationError(
                "{} must be between {} and {}.".format(
                    NUMERIC_LABELS.get(column, column),
                    low,
                    high,
                ),
                column,
            )

        cleaned[column] = value

    # ---- categorical fields ----
    for column in CATEGORICAL_FEATURES:
        raw = payload.get(column)

        if raw is None or str(raw).strip() == "":
            raise ValidationError(
                "{} is required.".format(
                    CATEGORICAL_LABELS.get(column, column)
                ),
                column,
            )

        value = str(raw).strip()

        if value not in CATEGORY_OPTIONS[column]:
            raise ValidationError(
                "{} must be one of: {}.".format(
                    CATEGORICAL_LABELS.get(column, column),
                    ", ".join(CATEGORY_OPTIONS[column]),
                ),
                column,
            )

        cleaned[column] = value

    return cleaned


# --------------------------------------------------------------------
# PREDICTION + EXPLAINABILITY
# --------------------------------------------------------------------

def explain_prediction(employee_frame, limit=8):
    """
    Per-employee feature contributions.

    For Logistic Regression the log-odds is a simple sum:

        log_odds = intercept + sum(transformed_value * coefficient)

    So `transformed_value * coefficient` is the exact contribution of
    each feature to THIS prediction. Nothing is estimated or invented.
    """

    transformed = preprocessor.transform(employee_frame)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = np.asarray(transformed)[0]

    contributions = transformed * COEFFICIENTS

    total_strength = float(np.abs(contributions).sum()) or 1.0

    explanation = []

    for name, contribution in zip(ENCODED_FEATURE_NAMES, contributions):
        contribution = float(contribution)

        explanation.append({
            "feature": make_readable_feature(name),
            "raw_feature": name,
            "contribution": contribution,
            "strength": abs(contribution),
            "direction": "increases" if contribution > 0 else "reduces",
            "share": round(abs(contribution) / total_strength * 100, 1),
        })

    explanation.sort(key=lambda item: item["strength"], reverse=True)

    top = explanation[:limit]

    # Relative bar width compared with the strongest factor shown.
    largest = max((item["strength"] for item in top), default=1.0) or 1.0

    for item in top:
        item["width"] = round(item["strength"] / largest * 100, 1)
        item["contribution"] = round(item["contribution"], 4)
        item["strength"] = round(item["strength"], 4)

    return top


def run_prediction(employee):
    """Run the trained pipeline and package everything the UI needs."""

    employee_frame = pd.DataFrame(
        [employee],
        columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES,
    )

    probability = float(model.predict_proba(employee_frame)[0, 1])

    prediction = int(probability >= THRESHOLD)

    if probability >= HIGH_RISK_CUTOFF:
        risk_level = "High"
    elif probability >= MEDIUM_RISK_CUTOFF:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return {
        "id": uuid.uuid4().hex[:12],
        "created_at": datetime.now().strftime("%d %b %Y, %H:%M"),
        "employee": employee,
        "prediction": "Yes" if prediction == 1 else "No",
        "prediction_label": (
            "Likely to Leave" if prediction == 1 else "Likely to Stay"
        ),
        "probability": round(probability, 4),
        "probability_percentage": round(probability * 100, 2),
        "risk_level": risk_level,
        "threshold": THRESHOLD,
        "threshold_percentage": round(THRESHOLD * 100, 0),
        "top_factors": explain_prediction(employee_frame),
    }


# --------------------------------------------------------------------
# ROUTES
# --------------------------------------------------------------------

@app.route("/")
def home():
    """Dashboard."""

    return render_template(
        "index.html",
        active_page="dashboard",
        model_card=MODEL_CARD,
        global_signals=GLOBAL_SIGNALS,
        training_profile=TRAINING_PROFILE,
        dataset=DATASET_INSIGHTS,
        dataset_files=DATASET_CANDIDATES,
        recent=list(RECENT_ASSESSMENTS),
    )


@app.route("/prediction")
def prediction_page():
    """Assessment wizard."""

    return render_template(
        "prediction.html",
        active_page="prediction",
        category_options=CATEGORY_OPTIONS,
        numeric_ranges=NUMERIC_RANGES,
        sample_profile=SAMPLE_PROFILE,
    )


@app.route("/predict", methods=["POST"])
def predict():
    """
    JSON API used by the wizard.

    Request : JSON object with the 30 model input fields
    Response: {"ok": true, "result_url": "/result/<id>", ...}
    """

    # Accept JSON (what the wizard sends) and fall back to form data so
    # the endpoint still works from a plain HTML form or curl.
    payload = request.get_json(silent=True)

    if payload is None:
        payload = request.form.to_dict() or None

    try:
        employee = clean_employee_data(payload)

    except ValidationError as error:
        return jsonify({
            "ok": False,
            "error": error.message,
            "field": error.field,
        }), 400

    try:
        result = run_prediction(employee)

    except Exception:
        # Log the real error for the developer, show a safe message to
        # the user instead of a Python traceback.
        app.logger.exception("Prediction failed")

        return jsonify({
            "ok": False,
            "error": (
                "The model could not score this employee. "
                "Please check the values and try again."
            ),
        }), 500

    store_result(result)

    return jsonify({
        "ok": True,
        "result_url": url_for("result_page", result_id=result["id"]),
        "probability": result["probability"],
        "probability_percentage": result["probability_percentage"],
        "prediction": result["prediction"],
        "prediction_label": result["prediction_label"],
        "risk_level": result["risk_level"],
    })


@app.route("/result/<result_id>")
def result_page(result_id):
    """Result page for a single assessment."""

    result = RESULTS.get(result_id)

    if result is None:
        return render_template(
            "result_missing.html",
            active_page="prediction",
        ), 404

    return render_template(
        "result.html",
        active_page="prediction",
        result=result,
        employee=result["employee"],
        model_card=MODEL_CARD,
    )


@app.route("/result")
def latest_result():
    """Convenience route: open the most recent assessment."""

    if not RECENT_ASSESSMENTS:
        return redirect(url_for("prediction_page"))

    return redirect(
        url_for("result_page", result_id=RECENT_ASSESSMENTS[0]["id"])
    )


# --------------------------------------------------------------------
# ERROR HANDLERS
# --------------------------------------------------------------------

@app.errorhandler(404)
def not_found(error):
    if request.path.startswith("/predict"):
        return jsonify({"ok": False, "error": "Not found."}), 404

    return render_template("error.html",
                           code=404,
                           message="That page does not exist."), 404


@app.errorhandler(500)
def server_error(error):
    app.logger.exception("Unhandled server error")

    if request.path.startswith("/predict"):
        return jsonify({
            "ok": False,
            "error": "Something went wrong on the server.",
        }), 500

    return render_template("error.html",
                           code=500,
                           message="Something went wrong on the server."), 500


# --------------------------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)
