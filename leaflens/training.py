"""Shared training helper used by baseline and transfer-learning scripts."""
import time
import numpy as np
from sklearn.metrics import f1_score
from . import config as C
from .data import load_images
from .features import get_features, extract_batch
from .models import LeafClassifier, fit_temperature
from .preprocess import random_color_cast
from .logging_utils import log_experiment


def train_one(name, extractor, estimator, splits, augment_copies=0, notes=""):
    tr, va = splits[splits.split == "train"], splits[splits.split == "val"]
    X, y = get_features(tr, extractor), tr.label.values
    if augment_copies:
        rng = np.random.default_rng(C.SEED)
        imgs = load_images(tr)
        for _ in range(augment_copies):
            Xa = extract_batch(extractor, [random_color_cast(im, rng) for im in imgs])
            X, y = np.vstack([X, Xa]), np.concatenate([y, tr.label.values])
    t0 = time.time()
    estimator.fit(X, y)
    classes = list(estimator.classes_)
    Xv = get_features(va, extractor)
    pv = estimator.predict_proba(Xv)
    yv = np.array([classes.index(l) for l in va.label])
    T = fit_temperature(pv, yv)
    f1 = f1_score(va.label, np.array(classes)[pv.argmax(1)], average="macro")
    model = LeafClassifier(name, extractor, estimator, classes, temperature=T,
                           meta={"trained_at": time.strftime("%Y-%m-%d %H:%M"), "val_macro_f1": float(f1),
                                 "n_train": int(len(y)), "augment_copies": augment_copies, "notes": notes})
    path = model.save()
    log_experiment("train", model=name, extractor=extractor, estimator=repr(estimator),
                   n_train=int(len(y)), augment_copies=augment_copies, temperature=T,
                   val_macro_f1=float(f1), seed=C.SEED, seconds=round(time.time() - t0, 1), saved=str(path))
    print(f"[train] {name:32s} val macro-F1={f1:.3f}  T={T:.2f}  -> {path.name}")
    return model
