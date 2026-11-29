"""LeafClassifier = feature extractor name + sklearn pipeline + temperature calibration + abstention threshold."""
import numpy as np
import joblib
from scipy.optimize import minimize_scalar
from . import config as C
from .features import extract_batch


def apply_temperature(p, T):
    z = np.log(np.clip(p, 1e-9, 1.0)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(p, y_idx):
    def nll(T):
        q = apply_temperature(p, T)
        return -np.log(np.clip(q[np.arange(len(y_idx)), y_idx], 1e-9, 1)).mean()
    return float(minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded").x)


class LeafClassifier:
    def __init__(self, name, extractor, pipeline, classes, temperature=1.0,
                 abstain_threshold=C.DEFAULT_ABSTAIN, meta=None):
        self.name, self.extractor, self.pipeline = name, extractor, pipeline
        self.classes = list(classes)
        self.temperature = temperature
        self.abstain_threshold = abstain_threshold
        self.meta = meta or {}

    @property
    def version(self):
        return f"{self.name}|{self.extractor}|{C.PREPROCESS_VERSION}|{self.meta.get('trained_at', '?')}"

    def proba_from_features(self, X, calibrated=True):
        p = self.pipeline.predict_proba(X)
        return apply_temperature(p, self.temperature) if calibrated else p

    def predict_proba(self, images, calibrated=True):
        return self.proba_from_features(extract_batch(self.extractor, images), calibrated)

    def save(self, path=None):
        path = path or C.MODELS / f"{self.name}.joblib"
        joblib.dump(self, path)
        return path


def load_model(path=None) -> LeafClassifier:
    path = path or C.MODELS / "best_model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - train models first (scripts/04..06)")
    return joblib.load(path)
