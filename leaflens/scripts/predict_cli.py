"""FR-05 command-line interface.   python scripts/predict_cli.py leaf1.jpg leaf2.jpg [--json]"""
import _bootstrap  # noqa
import argparse, json, sys
from leaflens import config as C
from leaflens.models import load_model
from leaflens.predict import predict_image

ap = argparse.ArgumentParser()
ap.add_argument("images", nargs="+")
ap.add_argument("--json", action="store_true")
a = ap.parse_args()
try:
    model = load_model()
except FileNotFoundError as e:
    sys.exit(f"ERROR: {e}")
print("SCOPE:", C.SCOPE_NOTICE, "\n")
for path in a.images:
    r = predict_image(path, model)
    if a.json:
        print(json.dumps({"file": path, **r}, indent=2)); continue
    print(f"== {path}")
    if r["status"] == "error":
        print("  ERROR:", r["message"]); continue
    for w in r["warnings"]:
        print("  QUALITY WARNING:", w)
    if r["status"] == "abstain":
        print(f"  ABSTAIN (no answer). Best guess '{r['top_guess']}' at {r['confidence']:.2f}")
        for x in r["reasons"]:
            print("   -", x)
    else:
        print(f"  Prediction: {r['label']}  (confidence {r['confidence']:.2f})")
    print("  Probabilities:", r["probabilities"])
    print("  Note:", r["disclaimer"], "| model:", r["model_version"])
