from flask import Flask, render_template, request, redirect, url_for, session
import os
import numpy as np
import joblib
import dill
import shap
import pandas as pd

from fuzzy.fuzzy_user import evaluate_fuzzy
from fuzzy.fuzzy_admin import run_cmeans, load_saved_clusters


app = Flask(__name__)
app.secret_key = "voltcity_secret_key"

USERS = {
    "user": {
        "username": "user",
        "password": "user123",
        "role": "user"
    },
    "admin": {
        "username": "admin",
        "password": "admin123",
        "role": "admin"
    }
}


FEATURES = [
    "Energy Consumed (kWh)",
    "Charging Time Difference (minutes)",
    "Charger Type",
    "Time of Day",
    "Day of Week",
    "User Type"
]

CATEGORICAL_OPTIONS = {
    "Charger Type": [("0", "Level 1"), ("1", "Level 2"), ("2", "DC Fast Charger")],
    "Time of Day": [("0", "Morning"), ("1", "Afternoon"), ("2", "Evening"), ("3", "Night")],
    "Day of Week": [("0", "Monday"), ("1", "Tuesday"), ("2", "Wednesday"), ("3", "Thursday"), ("4", "Friday"), ("5", "Saturday"), ("6", "Sunday")],
    "User Type": [("0", "Casual Driver"), ("1", "Commuter"), ("2", "Long-Distance Traveler")],
}


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
EXPLAINERS_DIR = os.path.join(BASE_DIR, "explainers")

DATA_PATH = "data/ev_charging_dataset_Final(in).csv"
df = pd.read_csv(DATA_PATH)
def load_artifact(path):
    """Try to load an artifact using dill first, then joblib. Return None on failure."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            return dill.load(f)
    except Exception:
        pass
    try:
        return joblib.load(path)
    except Exception:
        return None


cost_model = joblib.load(os.path.join(SAVED_MODELS_DIR, "cost_regression_model.pkl"))
time_model = joblib.load(os.path.join(SAVED_MODELS_DIR, "time_regression_model.pkl"))
long_model = joblib.load(os.path.join(SAVED_MODELS_DIR, "long_session_classifier.pkl"))



cost_shap_data = load_artifact(os.path.join(EXPLAINERS_DIR, "cost_shap_explainer.pkl"))
time_shap_data = load_artifact(os.path.join(EXPLAINERS_DIR, "shap_time_regression.pkl"))
long_shap_data = load_artifact(os.path.join(EXPLAINERS_DIR, "long_session_shap_explainer.pkl"))

cost_lime_data = load_artifact(os.path.join(EXPLAINERS_DIR, "lime_cost_regression.pkl"))
time_lime_data = load_artifact(os.path.join(EXPLAINERS_DIR, "lime_time_explanation.pkl"))
long_lime_data = load_artifact(os.path.join(EXPLAINERS_DIR, "lime_long_session_explainer.pkl"))

an = load_artifact(os.path.join(SAVED_MODELS_DIR, "anomaly_pipeline.pkl"))
anomaly_pipeline = an.get("pipeline")
anomaly_threshold = an.get("threshold")
#if an is None:
 #   if isinstance(an, dict) and "pipeline" in an:
  #      anomaly_pipeline = an.get("pipeline")
   #     anomaly_threshold = an.get("threshold")
    #else:
     #   anomaly_pipeline = an


def explain_anomaly(row, df, numeric_features, top_k=3):
    reasons = []
    for col in numeric_features:
        mean = df[col].mean()
        std = df[col].std()
        if std > 0:
            z = abs((row[col] - mean) / std)
            reasons.append((col, z))

    reasons = sorted(reasons, key=lambda x: x[1], reverse=True)
    return ", ".join([r[0] for r in reasons[:top_k]])

mab_art = load_artifact(os.path.join(SAVED_MODELS_DIR, "mab_policy.pkl"))
mab_policy = None
if mab_art is not None:
    mab_policy = mab_art
rl_art = load_artifact(os.path.join(SAVED_MODELS_DIR, "rl_policy.pkl"))
rl_policy = None
Q_rl = None
rl_actions = None
state_def = None

if rl_art is not None:
    rl_policy = rl_art
    Q_rl = rl_policy.get("Q")
    rl_actions = rl_policy.get("actions")
    state_def = rl_policy.get("state_definition")

def map_to_rl_state(time_of_day, cost_pred):
    tod = str(time_of_day)
    is_peak = tod in ["2", "3"]
    high_cost = cost_pred > 20

    if not is_peak and not high_cost:
        return 0
    if not is_peak and high_cost:
        return 1
    if is_peak and not high_cost:
        return 2
    return 3




cost_shap_explainer = None
time_shap_explainer = None
long_shap_explainer = None



if isinstance(cost_shap_data, dict) and "explainer" in cost_shap_data:
    cost_shap_explainer = cost_shap_data["explainer"]
else:
    cost_shap_explainer = cost_shap_data

if isinstance(time_shap_data, dict) and "explainer" in time_shap_data:
    time_shap_explainer = time_shap_data["explainer"]
else:
    time_shap_explainer = time_shap_data

if isinstance(long_shap_data, dict) and "explainer" in long_shap_data:
    long_shap_explainer = long_shap_data["explainer"]
else:
    long_shap_explainer = long_shap_data


def ensure_shap_explainer(candidate, model, train_X=None):
    """Return a callable SHAP explainer.

    If `candidate` is already a SHAP explainer (TreeExplainer/Explainer), return it.
    Otherwise, build a `shap.TreeExplainer` from `model` and optional `train_X`.
    """
    try:
        name = type(candidate).__name__
    except Exception:
        name = ""

    is_shap_like = False
    if callable(candidate):
        if hasattr(candidate, "shap_values") or name.lower().find("explainer") != -1:
            is_shap_like = True

    if is_shap_like:
        return candidate

    try:
        if train_X is not None:
            return shap.TreeExplainer(model, train_X)
        return shap.TreeExplainer(model)
    except Exception:
        try:
            return shap.Explainer(model)
        except Exception:
            return None

cost_train_X = None
time_train_X = None
if isinstance(cost_shap_data, dict) and "X_train" in cost_shap_data:
    cost_train_X = cost_shap_data["X_train"]
if isinstance(time_shap_data, dict) and "X_train" in time_shap_data:
    time_train_X = time_shap_data["X_train"]

cost_shap_explainer = ensure_shap_explainer(cost_shap_explainer, cost_model, cost_train_X)
time_shap_explainer = ensure_shap_explainer(time_shap_explainer, time_model, time_train_X)


def compute_shap_vals(loaded, sample, class_idx=None):
    """Normalize different saved explainer formats into a 1D shap values array for `sample`.

    loaded may be:
      - None -> return None
      - a dict with keys like 'explainer' or 'shap_values' -> handled
      - a callable SHAP explainer (shap.Explainer or TreeExplainer) -> call and extract `.values`
      - a precomputed numpy array of shap values -> index into it
    For classification with per-class SHAP, pass `class_idx` to select that column.
    """
    if loaded is None:
        return None

    if isinstance(loaded, dict):
        if "shap_values" in loaded:
            arr = loaded["shap_values"]
            try:
                if class_idx is None:
                    return arr[0]
                if arr.ndim == 3:
                    return arr[0, :, class_idx]
                if arr.ndim == 2 and class_idx is not None:
                    return arr[0]
            except Exception:
                return None
        if "explainer" in loaded:
            loaded = loaded["explainer"]

    if callable(loaded):
        try:
            res = loaded(sample)
        except Exception:
            try:
                res = loaded(sample[0])
            except Exception:
                return None

        if hasattr(res, "values"):
            vals = res.values
            try:
                if vals.ndim == 3 and class_idx is not None:
                    return vals[0, :, class_idx]
                return vals[0]
            except Exception:
                return None
        if hasattr(res, "shape"):
            try:
                if res.ndim == 3 and class_idx is not None:
                    return res[0, :, class_idx]
                return res[0]
            except Exception:
                return None

    if hasattr(loaded, "shape"):
        try:
            if loaded.ndim == 3 and class_idx is not None:
                return loaded[0, :, class_idx]
            return loaded[0]
        except Exception:
            return None

    return None


def normalize_lime_explanation(artifact):
    """Return list of (feature_condition, contribution) pairs for display, or None."""
    if artifact is None:
        return None
    if isinstance(artifact, dict):
        if "explanation" in artifact:
            artifact = artifact["explanation"]
        elif "explainer" in artifact and hasattr(artifact["explainer"], "as_list"):
            return None
    if hasattr(artifact, "as_list"):
        try:
            pairs = artifact.as_list()
            return pairs
        except Exception:
            return None
    if isinstance(artifact, list):
        return artifact
    return None


def compute_lime_pairs(artifact, sample, model_predict_fn=None, mode="regression"):
    """Return list of (feature_condition, contribution) pairs for a given sample.

    artifact may be:
      - None -> None
      - dict with 'explanation' -> use that (as_list)
      - dict with 'explainer' where explainer has explain_instance -> call it
      - list of pairs -> return as is
    """
    if artifact is None:
        return None

    if isinstance(artifact, dict) and "explanation" in artifact:
        expl = artifact["explanation"]
        if hasattr(expl, "as_list"):
            try:
                return expl.as_list()
            except Exception:
                return None
        if isinstance(expl, list):
            return expl

    explainer = None
    if isinstance(artifact, dict) and "explainer" in artifact:
        explainer = artifact["explainer"]
    elif hasattr(artifact, "explain_instance"):
        explainer = artifact

    if explainer is not None and hasattr(explainer, "explain_instance"):
        try:
            row = sample[0]
        except Exception:
            row = sample
        try:
            if mode == "classification" and model_predict_fn is not None:
                exp = explainer.explain_instance(row, model_predict_fn, num_features=len(FEATURES))
            else:
                exp = explainer.explain_instance(row, model_predict_fn or (lambda x: []), num_features=len(FEATURES))
            return exp.as_list()
        except Exception:
            return None

    if isinstance(artifact, list):
        return artifact

    return None


def inline_lime_explain(model, sample, train_X=None, feature_names=None, mode="regression", num_features=None):
    """Attempt to compute a LIME explanation on-the-fly using `lime` if available.

    Returns list of (feature_condition, contribution) pairs or None.
    """
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except Exception:
        return None


def compute_simple_lime(model, sample, train_X=None, feature_names=None, mode="regression"):
    """A very small LIME-like fallback: replace each feature with its training mean and measure prediction change.

    Returns list of (feature, contribution) pairs (feature, baseline - perturbed).
    """
    try:
        import numpy as _np
    except Exception:
        return None

    if feature_names is None:
        try:
            n = sample.shape[1]
            feature_names = [f"f{i}" for i in range(n)]
        except Exception:
            return None

    try:
        if mode == "classification" and hasattr(model, "predict_proba"):
            baseline = float(model.predict_proba(sample)[0][1])
        else:
            baseline = float(model.predict(sample)[0])
    except Exception:
        return None

    
    means = None
    if train_X is not None:
        try:
            arr = _np.asarray(train_X)
            means = arr.mean(axis=0)
        except Exception:
            means = None

    if means is None:
        try:
            data_path = os.path.join(BASE_DIR, 'data', 'ev_charging_dataset_Final(in).csv')
            df_tmp = pd.read_csv(data_path)
            cols = feature_names
            means = _np.array([df_tmp[c].mean() if c in df_tmp.columns else 0.0 for c in cols])
        except Exception:
            means = _np.zeros(len(feature_names))

    pairs = []
    for i, fname in enumerate(feature_names):
        try:
            pert = _np.array(sample, copy=True)
            pert[0, i] = float(means[i])
            if mode == "classification" and hasattr(model, "predict_proba"):
                p = float(model.predict_proba(pert)[0][1])
            else:
                p = float(model.predict(pert)[0])
            contribution = baseline - p
            pairs.append((fname, float(contribution)))
        except Exception:
            pairs.append((fname, 0.0))

    return pairs

def shap_text_summary(shap_values, feature_names, top_k=5):
    pairs = list(zip(feature_names, shap_values))
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)

    explanations = []
    for feature, value in pairs[:top_k]:
        if value > 0:
            explanations.append(f"{feature} increases the prediction")
        else:
            explanations.append(f"{feature} decreases the prediction")

    return explanations

@app.route("/")
def home():
    if "role" not in session:
        return redirect(url_for("login"))
    return redirect(url_for("admin_page") if session["role"] == "admin" else url_for("user_page"))


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None

    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        for info in USERS.values():
            if username == info["username"] and password == info["password"]:
                session["role"] = info["role"]
                return redirect(url_for("home"))

        error = "Invalid username or password"

    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/user", methods=["GET", "POST"])
def user_page():
    if session.get("role") != "user":
        return redirect(url_for("login"))

    cost_pred = None
    time_pred = None

    shap_exp = None
    lime_exp = None
    explanation_title = ""

    comfort_score = None
    strategy_label = None

    rl_action = None
    rl_state_desc = None

    urgency_val = None
    budget_val = None

    if request.method == "POST":
        target = request.form.get("prediction_target", "both")
        values = []

        for f in FEATURES:
            if f == "Charging Time Difference (minutes)":
                # Placeholder, model will predict this
                values.append(0.0)
            else:
                values.append(float(request.form[f]))

        sample = np.array([values])

        try:
            urgency_val = float(request.form.get("urgency", ""))
            budget_val = float(request.form.get("budget", ""))
        except Exception:
            urgency_val = None
            budget_val = None

        try:
            cost_pred = float(cost_model.predict(sample)[0])
        except Exception:
            cost_pred = None

        try:
            time_pred = float(time_model.predict(sample)[0])
        except Exception:
            time_pred = None

        try:
            if urgency_val is not None and budget_val is not None and cost_pred is not None and time_pred is not None:
                comfort_value, strategy_value = evaluate_fuzzy(
                    urgency_val,
                    budget_val,
                    time_pred,   
                    cost_pred    
                )

                comfort_score = round(float(comfort_value), 2)

                if strategy_value < 40:
                    strategy_label = "Slow & Cheap"
                elif strategy_value < 70:
                    strategy_label = "Balanced"
                else:
                    strategy_label = "Fast & Expensive"
            else:
                comfort_score = None
                strategy_label = None
        except Exception:
            comfort_score = None
            strategy_label = None

        if target in ("both", "cost"):
            cost_shap_vals = compute_shap_vals(cost_shap_explainer, sample)
            cost_shap_exp = (
                shap_text_summary(cost_shap_vals, FEATURES)
                if cost_shap_vals is not None
                else ["SHAP explanation unavailable"]
            )

            cost_lime_pairs = normalize_lime_explanation(cost_lime_data)
            if cost_lime_pairs is None:
                cost_lime_pairs = compute_lime_pairs(
                    cost_lime_data or cost_shap_data,
                    sample,
                    model_predict_fn=cost_model.predict,
                    mode="regression"
                )
                if cost_lime_pairs is None:
                    cost_lime_pairs = inline_lime_explain(
                        cost_model,
                        sample,
                        train_X=cost_train_X,
                        feature_names=FEATURES,
                        mode="regression"
                    )
                if cost_lime_pairs is None:
                    cost_lime_pairs = compute_simple_lime(
                        cost_model,
                        sample,
                        train_X=cost_train_X,
                        feature_names=FEATURES,
                        mode="regression"
                    )

            cost_lime_exp = cost_lime_pairs if cost_lime_pairs is not None else []

        if target in ("both", "time"):
            time_shap_vals = compute_shap_vals(time_shap_explainer, sample)
            time_shap_exp = (
                shap_text_summary(time_shap_vals, FEATURES)
                if time_shap_vals is not None
                else ["SHAP explanation unavailable"]
            )

            time_lime_pairs = normalize_lime_explanation(time_lime_data)
            if time_lime_pairs is None:
                time_lime_pairs = compute_lime_pairs(
                    time_lime_data or time_shap_data,
                    sample,
                    model_predict_fn=time_model.predict,
                    mode="regression"
                )
                if time_lime_pairs is None:
                    time_lime_pairs = inline_lime_explain(
                        time_model,
                        sample,
                        train_X=time_train_X,
                        feature_names=FEATURES,
                        mode="regression"
                    )
                if time_lime_pairs is None:
                    time_lime_pairs = compute_simple_lime(
                        time_model,
                        sample,
                        train_X=time_train_X,
                        feature_names=FEATURES,
                        mode="regression"
                    )

            time_lime_exp = time_lime_pairs if time_lime_pairs is not None else []

        if target == "cost":
            shap_exp = cost_shap_exp
            lime_exp = cost_lime_exp
            explanation_title = "SHAP Explanation (Cost)"
        elif target == "time":
            shap_exp = time_shap_exp
            lime_exp = time_lime_exp
            explanation_title = "SHAP Explanation (Time)"
        else:
            shap_exp = cost_shap_exp if "cost_shap_exp" in locals() else ["SHAP explanation unavailable"]
            lime_exp = cost_lime_exp if "cost_lime_exp" in locals() else []
            explanation_title = "SHAP Explanation (Cost)"

        
        try:
            if cost_pred is not None and Q_rl is not None and rl_actions is not None and state_def is not None:
                time_of_day = request.form.get("Time of Day", "")
                state = map_to_rl_state(time_of_day, cost_pred)
                rl_action = rl_actions[int(np.argmax(Q_rl[state]))]
                rl_state_desc = state_def[state]
        except Exception:
            rl_action = None
            rl_state_desc = None

    return render_template(
        "user.html",
        cost_pred=cost_pred,
        time_pred=time_pred,
        shap_exp=shap_exp,
        lime_exp=(lime_exp if lime_exp is not None else []),
        explanation_title=explanation_title,
        categorical_options=CATEGORICAL_OPTIONS,
        comfort_score=comfort_score,
        strategy_label=strategy_label,
        rl_action=rl_action,
        rl_state_desc=rl_state_desc,

        urgency=urgency_val,
        budget=budget_val,
    )



@app.route("/admin", methods=["GET", "POST"])
def admin_page():
    if session.get("role") != "admin":
        return redirect(url_for("login"))

    probability = None
    shap_exp = None
    lime_exp = None
    anomaly_score = None
    anomaly_label = None
    mab_choice = None
    mab_Q = None
    clusters = None

    if request.method == "POST":
        clusters = None

        if request.method == "POST" and request.form.get("run_clusters"):
            try:
                from fuzzy.fuzzy_admin import run_cmeans

                cluster_k = int(request.form.get("cluster_k", 3))

                cluster_features = [
                    "Energy Consumed (kWh)",
                    "Charging Time Difference (minutes)",
                    "Charging Cost (USD)"
                ]

                df_cluster = df[cluster_features].dropna().copy()

                if len(df_cluster) >= cluster_k:
                    clusters = run_cmeans(
                        df_cluster,
                        features=cluster_features,
                        k=cluster_k
                    )
                else:
                    clusters = None

            except Exception as e:
                print("Clustering error:", e)
                clusters = None

        else:
            try:
                raw_values = [float(request.form[f]) for f in FEATURES]
            except Exception:
                raw_values = None

            if raw_values is not None:

                sample = np.array([raw_values])

                probability_raw = float(long_model.predict_proba(sample)[0][1])
                probability = int(probability_raw >= 0.5)

                shap_vals = compute_shap_vals(
                    long_shap_explainer,
                    sample,
                    class_idx=1
                )

                if shap_vals is not None:
                    shap_exp = shap_text_summary(shap_vals, FEATURES)
                else:
                    shap_exp = ["SHAP explanation unavailable"]

                lime_pairs = normalize_lime_explanation(long_lime_data)

                if lime_pairs is None:
                    lime_pairs = compute_lime_pairs(
                        long_lime_data,
                        sample,
                        model_predict_fn=long_model.predict_proba,
                        mode="classification"
                    )

                    if lime_pairs is None:
                        lime_pairs = compute_simple_lime(
                            long_model,
                            sample,
                            train_X=cost_train_X or time_train_X,
                            feature_names=FEATURES,
                            mode="classification"
                        )

                lime_exp = lime_pairs if lime_pairs is not None else []

                if anomaly_pipeline is not None:
                    try:
                        num_features = [
                            "Energy Consumed (kWh)",
                            "Charging Time Difference (minutes)"
                        ]
                        cat_features = [
                            "Charger Type",
                            "Time of Day",
                            "Day of Week",
                            "User Type"
                        ]

                        raw_num = {f: float(request.form[f]) for f in num_features}
                        raw_cat = {f: int(request.form[f]) for f in cat_features}

                        anomaly_sample = pd.DataFrame([{
                            **raw_num,
                            **raw_cat
                        }])

                        a_score = float(anomaly_pipeline.decision_function(anomaly_sample)[0])
                        anomaly_score = round(a_score, 4)

                        if anomaly_threshold is not None:
                            anomaly_label = "Anomalous" if a_score < anomaly_threshold else "Normal"
                        else:
                            anomaly_label = "Anomalous" if a_score < 0 else "Normal"

                    except Exception as e:
                        print("Anomaly detection error:", e)
                        anomaly_score = None
                        anomaly_label = None



                # ---------- MAB ----------
                if mab_policy is not None:
                    try:
                        Q_vals = mab_policy.get("Q", mab_policy) if isinstance(mab_policy, dict) else mab_policy
                        if isinstance(Q_vals, dict):
                            mab_Q = Q_vals
                            mab_choice = max(Q_vals, key=Q_vals.get)
                    except Exception:
                        mab_choice = None
                        mab_Q = None

    return render_template(
        "admin.html",
        probability=probability,
        shap_exp=shap_exp,
        lime_exp=lime_exp,
        shap_explanation=shap_exp,
        lime_explanation=lime_exp,
        long_features=FEATURES,
        categorical_options=CATEGORICAL_OPTIONS,
        clusters=clusters,
        anomaly_score=anomaly_score,
        anomaly_label=anomaly_label,
        mab_choice=mab_choice,
        mab_Q=mab_Q,
    )
@app.route("/admin/anomalies", methods=["GET", "POST"])
def admin_station_anomalies():

    df = pd.read_csv("data/ev_charging_dataset_Final(in).csv")

    STATION_COL = "Charging Station Location"

    stations = sorted(df[STATION_COL].dropna().unique().tolist())

    selected_station = None
    anomalies = []

    FEATURES = [
        "Energy Consumed (kWh)",
        "Charging Time Difference (minutes)",
        "Charger Type",
        "Time of Day",
        "Day of Week",
        "User Type",
    ]


    CATEGORICAL_MAPS = {
        "Charger Type": {
            "Level 1": 0,
            "Level 2": 1,
            "DC Fast": 2,
        },
        "Time of Day": {
            "Morning": 0,
            "Afternoon": 1,
            "Evening": 2,
            "Night": 3,
        },
        "Day of Week": {
            "Monday": 0,
            "Tuesday": 1,
            "Wednesday": 2,
            "Thursday": 3,
            "Friday": 4,
            "Saturday": 5,
            "Sunday": 6,
        },
        "User Type": {
            "Casual Driver": 0,
            "Frequent Driver": 1,
            "Fleet": 2,
        },
    }

    if request.method == "POST":

        selected_station = request.form.get("station")

        if selected_station:

            df_encoded = df.copy()
            for col, mapping in CATEGORICAL_MAPS.items():
                if col in df_encoded.columns:
                    df_encoded[col] = df_encoded[col].map(mapping)

            df_encoded = df_encoded.dropna(subset=[
                "Energy Consumed (kWh)",
                "Charging Time Difference (minutes)",
            ])

            df_encoded["score"] = anomaly_pipeline.decision_function(
                df_encoded[FEATURES]
            )

           
            df_encoded["anomaly"] = (
                anomaly_pipeline.predict(df_encoded[FEATURES]) == -1
            )

           
            df_station = df_encoded[
                df_encoded[STATION_COL] == selected_station
            ].copy()

            numeric_features = [
                "Energy Consumed (kWh)",
                "Charging Time Difference (minutes)",
                "Charging Cost (USD)",
            ]

            df_station["reason"] = df_station.apply(
                lambda row: explain_anomaly(
                    row,
                    df_station,
                    numeric_features
                ),
                axis=1
            )

            anomalies = (
                df_station
                .sort_values("score")
                .to_dict(orient="records")
            )

    return render_template(
        "admin_anomalies.html",
        stations=stations,
        selected_station=selected_station,
        anomalies=anomalies
    )


if __name__ == "__main__":
    app.run(debug=True)
    
