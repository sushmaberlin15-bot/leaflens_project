"""FR-02 (part 1) / CP-3: simple image-feature baselines (+ majority-class reference)."""
import _bootstrap  # noqa
import argparse
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from leaflens import config as C
from leaflens.data import load_splits
from leaflens.features import HANDCRAFTED
from leaflens.training import train_one

ap = argparse.ArgumentParser()
ap.add_argument("--augment-color", type=int, default=2, help="colour-cast copies for the *_coloraug mitigation model (0=off)")
a = ap.parse_args()
sp = load_splits()
train_one("majority_class", HANDCRAFTED, DummyClassifier(strategy="prior"), sp, notes="reference: always predicts most frequent class")
train_one("baseline_lr", HANDCRAFTED,
          make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=C.SEED)), sp)
train_one("baseline_rf", HANDCRAFTED,
          RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=C.SEED), sp)
if a.augment_color:
    train_one("baseline_lr_coloraug", HANDCRAFTED,
              make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=C.SEED)),
              sp, augment_copies=a.augment_color, notes="mitigation for colour/device shift (AT-03)")
