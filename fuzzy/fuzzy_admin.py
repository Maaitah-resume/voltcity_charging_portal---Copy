import os
import dill
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import skfuzzy as fuzz


def run_cmeans(df, features, k, m=2.0, error=0.005, maxiter=1000):
    """Run fuzzy c-means clustering on `df[features]`.

    Returns a dict with centers, u (membership matrix), labels, summaries.
    Also saves the result under `explainers/fuzzy_clusters.pkl` if folder exists.
    """
    X = df[features].copy()
    X = X.dropna()
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.values)

    cntr, u,u0, d,jm, p, fpc = fuzz.cluster.cmeans(Xs.T, c=k, m=m, error=error, maxiter=maxiter, init=None)
    labels = np.argmax(u, axis=0)
    centers_scaled = cntr
    centers = scaler.inverse_transform(centers_scaled)

    summaries = []
    Xvals = X.values
    for ci in range(k):
        mem = u[ci]
        weights = mem / mem.sum()
        mean = (weights @ Xvals)
        var = (weights @ (Xvals - mean) ** 2)
        std = np.sqrt(var)
        summaries.append({'cluster': int(ci), 'center': centers[ci].tolist(), 'mean': mean.tolist(), 'std': std.tolist(), 'fpc': float(fpc)})

    result = {
        'k': int(k),
        'features': features,
        'centers': centers.tolist(),
        'u': u.tolist(),
        'labels': labels.tolist(),
        'summaries': summaries,
        'fpc': float(fpc)
    }

    explainers_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'explainers')
    explainers_dir = os.path.normpath(explainers_dir)
    try:
        os.makedirs(explainers_dir, exist_ok=True)
        with open(os.path.join(explainers_dir, 'fuzzy_clusters.pkl'), 'wb') as f:
            dill.dump(result, f)
    except Exception:
        pass

    return result

def load_saved_clusters(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'explainers', 'fuzzy_clusters.pkl')
    path = os.path.normpath(path)
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'rb') as f:
            return dill.load(f)
    except Exception:
        return None
