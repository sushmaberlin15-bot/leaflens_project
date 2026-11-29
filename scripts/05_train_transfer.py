"""FR-02 (part 2): transfer-learning candidate = frozen ImageNet CNN features + logistic-regression head.
Needs: pip install torch torchvision (weights are downloaded once on first run => internet needed that one time)."""
import _bootstrap  # noqa
import argparse
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from leaflens import config as C
from leaflens.data import load_splits
from leaflens.features import BACKBONES
from leaflens.training import train_one

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default="mobilenet_v3_small", choices=BACKBONES)
ap.add_argument("--augment-color", type=int, default=0, help="colour-cast copies per train image (0=off)")
a = ap.parse_args()
try:
    sp = load_splits()
    name = f"transfer_{a.backbone}" + ("_coloraug" if a.augment_color else "")
    train_one(name, a.backbone,
              make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced", random_state=C.SEED)),
              sp, augment_copies=a.augment_color, notes="frozen pretrained backbone + LR head")
except RuntimeError as e:
    print(f"[skip] transfer learning not run: {e}")
