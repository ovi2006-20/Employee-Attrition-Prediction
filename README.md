# ATTRISENSE AI — Employee Intelligence Platform

A Flask application that scores an individual employee's attrition risk
with a pre-trained scikit-learn pipeline, and explains each prediction
using the model's own coefficients.

The model is **not** trained by this app. `attrition_model.pkl` is the
source of truth and is loaded as-is.

---

## Stack

Python · Flask · pandas · scikit-learn · joblib · HTML · CSS · JavaScript

---

## Project structure

```
Employee_Attrition_Prediction/
├── app.py                 # Flask routes, validation, prediction, explainability
├── attrition_model.pkl    # Trained pipeline (DO NOT modify or retrain)
├── check_model.py         # Prints the pipeline structure
├── explain_model.py       # Prints every feature and coefficient
├── requirements.txt
│
├── templates/
│   ├── base.html          # Shared shell: head, top navigation, script tag
│   ├── index.html         # Dashboard
│   ├── prediction.html    # 4-step assessment wizard
│   ├── result.html        # Result + model signals
│   ├── result_missing.html
│   └── error.html
│
└── static/
    ├── style.css          # One design system for all pages
    └── script.js          # All front-end interaction
```

---

## Running it

From the project folder, in VS Code's terminal:

```bash
# 1. create + activate a virtual environment (first time only)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. install dependencies
pip install -r requirements.txt

# 3. run
python app.py
```

Then open <http://127.0.0.1:5000>.

> **scikit-learn must be 1.6.1.** The pickle was saved with that version
> and raises `AttributeError: Can't get attribute '_RemainderColsList'`
> on 1.8.x. Pinning the version is enough — no retraining required.

---

## How a prediction flows

```
Dashboard  →  /prediction  →  wizard steps 1-4  →  Review
                                                     │
                                          POST JSON to /predict
                                                     │
                              validation → attrition_model.pkl
                                                     │
                       probability · threshold 0.40 · risk band
                              · per-feature contributions
                                                     │
                                       {"result_url": "/result/<id>"}
                                                     │
                                          browser navigates to
                                              /result/<id>
```

Results are stored in memory (the newest 50) and keyed by a short id, so
the result page has a clean, shareable-while-running URL. They are
cleared when Flask restarts.

### Routes

| Route            | Method | Purpose                                    |
|------------------|--------|--------------------------------------------|
| `/`              | GET    | Dashboard                                  |
| `/prediction`    | GET    | Assessment wizard                          |
| `/predict`       | POST   | JSON API — runs the model, returns a result id |
| `/result/<id>`   | GET    | Result page for one assessment             |
| `/result`        | GET    | Redirects to the most recent assessment    |

---

## Model

| | |
|---|---|
| Algorithm | `LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)` |
| Preprocessing | `StandardScaler` on 23 numeric columns, `OneHotEncoder` on 7 categorical columns |
| Encoded features | 51 |
| Training rows | 1,176 |
| Threshold | `0.40` |
| Risk bands | `>= 0.70` High · `>= 0.40` Medium · `< 0.40` Low |

### Explainability

For logistic regression the log-odds is exactly

```
log_odds = intercept + Σ (encoded_value × coefficient)
```

so `encoded_value × coefficient` is the precise contribution of each
feature to that one prediction. The result page shows the eight largest
contributions, their direction and their share of the total signal
strength. Nothing is estimated, approximated or invented.

---

## Optional: dataset analytics

The dashboard shows dataset-wide statistics — historical attrition rate,
department mix, overtime split, and the model-scored risk distribution —
only when the HR dataset CSV is present next to `app.py`. Accepted file
names:

```
WA_Fn-UseC_-HR-Employee-Attrition.csv
HR-Employee-Attrition.csv
attrition.csv
dataset.csv
```

Add the file and restart the app. Without it, the dashboard says so
plainly and falls back to figures read from the trained pipeline itself
— it never displays invented company numbers.

---

## Note on use

The score is a statistical association learned from historical data, not
a prediction of what any individual will do, and not a basis for an
employment decision on its own.
