import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, recall_score


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    tot, e = len(conf), 0.0
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.sum() / tot * abs(correct[m].mean() - conf[m].mean())
            rows.append((lo, hi, conf[m].mean(), correct[m].mean(), int(m.sum())))
    return float(e), pd.DataFrame(rows, columns=["lo", "hi", "mean_conf", "accuracy", "n"])


def summarize(y_true, proba, classes, threshold):
    classes = np.array(classes)
    pred = classes[proba.argmax(1)]
    conf = proba.max(1)
    correct = (pred == np.asarray(y_true)).astype(float)
    e, rel = ece(conf, correct)
    keep = conf >= threshold
    out = {"n": len(y_true), "accuracy": accuracy_score(y_true, pred),
           "macro_f1": f1_score(y_true, pred, average="macro", labels=classes, zero_division=0),
           "ece": e, "mean_conf": float(conf.mean()),
           "coverage_at_thr": float(keep.mean()),
           "sel_acc_at_thr": float(correct[keep].mean()) if keep.any() else float("nan"),
           "abstain_rate": float(1 - keep.mean())}
    rec = recall_score(y_true, pred, labels=classes, average=None, zero_division=0)
    cm = confusion_matrix(y_true, pred, labels=classes)
    return out, dict(zip(classes, rec)), cm, pred, conf, rel


def coverage_curve(y_true, proba, classes):
    classes = np.array(classes)
    pred, conf = classes[proba.argmax(1)], proba.max(1)
    correct = pred == np.asarray(y_true)
    rows = []
    for t in np.linspace(0.3, 0.99, 36):
        k = conf >= t
        rows.append((t, k.mean(), correct[k].mean() if k.any() else np.nan))
    return pd.DataFrame(rows, columns=["threshold", "coverage", "selective_accuracy"])


def tune_threshold(y_true, proba, classes, target, min_cov=0.5, default=0.6):
    cc = coverage_curve(y_true, proba, classes)
    ok = cc[(cc.selective_accuracy >= target) & (cc.coverage >= min_cov) & (cc.threshold >= 0.5)]
    return float(ok.threshold.min()) if len(ok) else default
