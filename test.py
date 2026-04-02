import os
import joblib
import dill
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


an = load_artifact(os.path.join(r"C:\Users\maait\Desktop\voltcity_charging_portal\saved_models", "anomaly_pipeline.pkl"))
anomaly_pipeline = an.get("pipeline")
anomaly_threshold = an.get("threshold")
print(anomaly_threshold)
print(anomaly_pipeline)