# ⚡ VoltCity Charging Portal

An intelligent, AI-powered Electric Vehicle (EV) charging management platform built with Flask. VoltCity combines predictive machine learning, explainable AI, fuzzy logic, anomaly detection, and reinforcement learning to give both EV drivers and station administrators deep, actionable insights into charging sessions.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Machine Learning Pipeline](#machine-learning-pipeline)
  - [Predictive Models](#predictive-models)
  - [Explainability (SHAP & LIME)](#explainability-shap--lime)
  - [Anomaly Detection](#anomaly-detection)
  - [Fuzzy Logic System](#fuzzy-logic-system)
  - [Multi-Armed Bandit (MAB)](#multi-armed-bandit-mab)
  - [Reinforcement Learning (RL)](#reinforcement-learning-rl)
- [Portal Roles & Pages](#portal-roles--pages)
  - [User Portal](#user-portal)
  - [Admin Portal](#admin-portal)
- [Input Features](#input-features)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [Default Credentials](#default-credentials)
- [Dataset](#dataset)
- [Notebooks](#notebooks)
- [Future Improvements](#future-improvements)

---

## Overview

VoltCity is a full-stack EV charging analytics and decision-support portal. It is designed for two audiences:

- **EV Drivers (Users):** Submit their session parameters and receive predicted charging cost and time, along with AI-generated explanations and a personalized charging strategy recommendation.
- **Station Administrators:** Monitor long-session risk, detect anomalous charging behaviour per station, inspect cluster patterns in session data, and receive policy recommendations from a trained MAB agent.

The platform is unique in that it is not just a prediction interface — it layers multiple AI paradigms (supervised ML, XAI, fuzzy inference, MAB, and RL) to provide both transparency and actionable guidance.

---

## Key Features

- **Cost & Time Prediction** — Gradient-boosted regression models predict the expected charging cost (USD) and session duration (minutes) from session parameters.
- **Long Session Classification** — A binary classifier flags sessions likely to run unexpectedly long, helping admins plan capacity.
- **SHAP Explanations** — Feature-level SHAP values surface which factors drove each prediction, displayed in human-readable text summaries.
- **LIME Explanations** — Local surrogate explanations provide an independent second opinion on model behaviour for every prediction.
- **Fuzzy Logic Comfort Scoring** — A Mamdani-style fuzzy inference system scores driver comfort and recommends a charging strategy (Slow & Cheap / Balanced / Fast & Expensive) based on urgency, budget, predicted time, and predicted cost.
- **Anomaly Detection** — An Isolation Forest pipeline (or similar) scores each session and flags anomalies; the admin can drill down by station to find suspicious sessions and see the top contributing features.
- **C-Means Clustering** — Admins can cluster historical sessions by energy, time, and cost to uncover usage patterns.
- **Multi-Armed Bandit Policy** — A pre-trained MAB agent recommends the best-performing charging action based on learned Q-values.
- **Reinforcement Learning Policy** — A Q-table RL agent maps the current state (time-of-day × cost level) to an optimal action recommendation.
- **Role-based Access Control** — Separate user and admin portals with session-based authentication.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Web Framework | Flask (Python) |
| ML / Numerics | scikit-learn, NumPy, Pandas |
| Explainability | SHAP, LIME (`lime`) |
| Fuzzy Logic | Custom fuzzy module (`fuzzy/`) |
| Model Serialisation | joblib, dill |
| Frontend | HTML, Jinja2 templates, static assets |
| Notebooks | Jupyter Notebook |
| Language | Python 3 |

---

## Project Structure

```
voltcity_charging_portal/
│
├── app.py                          # Flask application — routes, model loading, inference logic
├── test.py                         # Test scripts
├── requirements.txt                # Python dependencies
├── explainer                       # (file) top-level explainer entry point
│
├── data/
│   └── ev_charging_dataset_Final(in).csv   # Main EV charging dataset
│
├── notebooks/                      # Jupyter notebooks for model training & EDA
│
├── fuzzy/
│   ├── fuzzy_user.py               # Mamdani fuzzy inference for user comfort & strategy
│   └── fuzzy_admin.py              # C-means fuzzy clustering for admin analytics
│
├── anomaly_detection/              # Scripts / notebooks for anomaly model development
│
├── RL_MAB/                         # Reinforcement learning & multi-armed bandit experiments
│
├── explainers/                     # Serialised SHAP/LIME explainer artefacts
│   ├── cost_shap_explainer.pkl
│   ├── shap_time_regression.pkl
│   ├── long_session_shap_explainer.pkl
│   ├── lime_cost_regression.pkl
│   ├── lime_time_explanation.pkl
│   └── lime_long_session_explainer.pkl
│
├── saved_models/                   # Trained model artefacts
│   ├── cost_regression_model.pkl
│   ├── time_regression_model.pkl
│   ├── long_session_classifier.pkl
│   ├── anomaly_pipeline.pkl
│   ├── mab_policy.pkl
│   └── rl_policy.pkl
│
├── templates/                      # Jinja2 HTML templates
│   ├── login.html
│   ├── user.html
│   ├── admin.html
│   └── admin_anomalies.html
│
└── static/                         # CSS, JS, images
```

---

## Machine Learning Pipeline

### Predictive Models

Three supervised models are loaded at startup from `saved_models/`:

| Model | File | Task | Output |
|---|---|---|---|
| Cost Regressor | `cost_regression_model.pkl` | Regression | Predicted charging cost (USD) |
| Time Regressor | `time_regression_model.pkl` | Regression | Predicted charging duration (minutes) |
| Long Session Classifier | `long_session_classifier.pkl` | Binary Classification | Probability that a session will run long |

All three models share the same six input features and are serialised with `joblib`.

---

### Explainability (SHAP & LIME)

Every prediction is accompanied by two independent explanation methods.

**SHAP (SHapley Additive exPlanations)**

- Pre-computed or on-the-fly `TreeExplainer` / `shap.Explainer` instances are loaded for each model.
- `compute_shap_vals()` handles multiple saved formats (dict with `explainer` key, raw arrays, callable explainers) and normalises them to a 1-D per-sample array.
- `shap_text_summary()` ranks the top-5 features by absolute SHAP value and returns human-readable sentences such as *"Energy Consumed (kWh) increases the prediction"*.

**LIME (Local Interpretable Model-agnostic Explanations)**

- Saved LIME explanation objects are loaded per model.
- A four-level fallback chain ensures an explanation is always produced:
  1. Use the saved `explanation.as_list()` if available.
  2. Call a saved `LimeTabularExplainer.explain_instance()`.
  3. Fit a new LIME explainer on-the-fly.
  4. Fall back to `compute_simple_lime()` — a lightweight perturbation-based approximation that replaces each feature with its training mean and measures the resulting prediction shift.

---

### Anomaly Detection

The anomaly pipeline (`anomaly_pipeline.pkl`) accepts a mixed-type session record (numeric + encoded categorical features) and returns:

- **Decision score** — a continuous anomaly score (higher = more normal).
- **Label** — `"Normal"` or `"Anomalous"`, determined against a saved threshold.

The admin station-anomalies view (`/admin/anomalies`) loads the full dataset, scores every record, filters by the selected station, and explains each anomalous session by ranking features by their Z-score deviation from the station mean via `explain_anomaly()`.

---

### Fuzzy Logic System

**User-facing (`fuzzy/fuzzy_user.py`)**

`evaluate_fuzzy(urgency, budget, predicted_time, predicted_cost)` implements a Mamdani fuzzy inference system with four inputs. It returns:

- **Comfort Score (0–100)** — how comfortable the predicted session will be for the driver.
- **Strategy Value** — mapped to a label:
  - `< 40` → *Slow & Cheap*
  - `40–70` → *Balanced*
  - `> 70` → *Fast & Expensive*

**Admin-facing (`fuzzy/fuzzy_admin.py`)**

`run_cmeans(df, features, k)` applies fuzzy C-means clustering to session data. Admins can choose the number of clusters and the features to cluster on (energy, time, cost). `load_saved_clusters()` loads any previously persisted cluster results.

---

### Multi-Armed Bandit (MAB)

A pre-trained MAB policy is loaded from `mab_policy.pkl`. The policy stores a Q-value dictionary mapping charging actions to their estimated rewards. At inference time:

- The action with the highest Q-value is selected as `mab_choice`.
- All Q-values are passed to the template for display, allowing admins to compare action values.

---

### Reinforcement Learning (RL)

A tabular Q-learning policy is loaded from `rl_policy.pkl`. It stores:

| Key | Description |
|---|---|
| `Q` | Q-table mapping states to action values |
| `actions` | List of action labels |
| `state_definition` | Human-readable description of each state |

The state space is defined by `map_to_rl_state(time_of_day, cost_pred)`:

| State | Condition |
|---|---|
| 0 | Off-peak, low cost |
| 1 | Off-peak, high cost |
| 2 | Peak, low cost |
| 3 | Peak, high cost |

The recommended action is `argmax Q[state]`, displayed alongside the state description to the user.

---

## Portal Roles & Pages

### User Portal

**Route:** `/user`

Users submit a charging session form with their session parameters. Upon submission they receive:

- **Predicted Cost (USD)** from the cost regression model.
- **Predicted Charging Time (minutes)** from the time regression model.
- **SHAP Explanation** — top feature influences on the selected prediction target (cost, time, or both).
- **LIME Explanation** — local feature contributions.
- **Comfort Score & Strategy** — fuzzy system output if urgency and budget are provided.
- **RL Action Recommendation** — the optimal charging action for the inferred state.

Users can also choose the `prediction_target` (cost / time / both) to focus the explanation panel.

---

### Admin Portal

**Route:** `/admin`

Admins access two views:

**Main admin page** — for a given session input:

- **Long Session Probability** — binary classification result (0 or 1 at 0.5 threshold).
- **SHAP & LIME Explanations** — for the long-session classifier.
- **Anomaly Score & Label** — isolation pipeline result for the submitted session.
- **MAB Recommendation** — best action from the trained bandit policy with full Q-values.
- **Fuzzy C-Means Clustering** — trigger on-demand clustering of historical data by selecting the number of clusters.

**Station Anomalies page** (`/admin/anomalies`) — select a charging station to:

- See every session scored by the anomaly pipeline.
- Identify anomalous sessions at a glance.
- Understand *why* each session is anomalous via the top Z-score features.

---

## Input Features

All models share the same six features:

| Feature | Type | Options / Range |
|---|---|---|
| Energy Consumed (kWh) | Numeric | Continuous |
| Charging Time Difference (minutes) | Numeric | Continuous (used as placeholder; predicted by time model) |
| Charger Type | Categorical | Level 1 (0), Level 2 (1), DC Fast Charger (2) |
| Time of Day | Categorical | Morning (0), Afternoon (1), Evening (2), Night (3) |
| Day of Week | Categorical | Monday (0) … Sunday (6) |
| User Type | Categorical | Casual Driver (0), Commuter (1), Long-Distance Traveler (2) |

Additional user inputs for the fuzzy system:

| Field | Range |
|---|---|
| Urgency | 0–10 |
| Budget (USD) | Continuous |

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/Maaitah-resume/voltcity_charging_portal---Copy.git
cd voltcity_charging_portal---Copy

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note:** The application requires pre-trained model artefacts in `saved_models/` and explainer artefacts in `explainers/`. These are generated by running the notebooks in the `notebooks/` directory before starting the app.

---

## Running the Application

```bash
python app.py
```

The development server starts on `http://127.0.0.1:5000` by default.

---

## Default Credentials

| Role | Username | Password |
|---|---|---|
| User | `user` | `user123` |
| Admin | `admin` | `admin123` |

> ⚠️ These are development credentials. Do not use them in a production deployment. Replace with a proper authentication system and store credentials securely.

---

## Dataset

The application loads `data/ev_charging_dataset_Final(in).csv` at startup. This dataset underpins:

- Training baselines for on-the-fly LIME approximations.
- Anomaly scoring of historical station sessions.
- C-means clustering in the admin portal.

The dataset contains EV charging session records with columns including Energy Consumed, Charging Time Difference, Charging Cost, Charger Type, Time of Day, Day of Week, User Type, and Charging Station Location.

---

## Notebooks

The `notebooks/` directory contains Jupyter notebooks covering the full ML development lifecycle:

- Exploratory Data Analysis (EDA)
- Feature engineering and encoding
- Training the cost and time regression models
- Training the long-session classifier
- Building and serialising SHAP/LIME explainers
- Anomaly detection model development (see also `anomaly_detection/`)
- Fuzzy system design
- MAB and RL experiments (see also `RL_MAB/`)

Run notebooks in order to regenerate all artefacts before starting the Flask app.

---

## Future Improvements

- **Authentication hardening** — replace hardcoded credentials with a database-backed user model and hashed passwords.
- **Real-time data ingestion** — connect to live OCPP charging station data streams.
- **Interactive SHAP charts** — render SHAP waterfall / force plots in-browser using the `shap` JS library.
- **User history** — persist session predictions per user and display trends over time.
- **Containerisation** — add a `Dockerfile` and `docker-compose.yml` for portable deployment.
- **CI/CD pipeline** — add GitHub Actions for linting, testing, and deployment.
- **Model retraining triggers** — automate retraining when data drift is detected.
- **Multi-language support** — internationalise the templates for wider accessibility.

---

## License

This project is currently unlicensed. Add a `LICENSE` file to define usage rights.

---

*Built with ⚡ by [Maaitah-resume](https://github.com/Maaitah-resume)*
