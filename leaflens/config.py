"""Central configuration. Change values here, not inside scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
IMG_DIR = DATA_RAW / "images"
META_CSV = DATA_RAW / "metadata.csv"          # raw records: never modified by code
PROCESSED = ROOT / "data" / "processed"
MANIFEST = PROCESSED / "manifest.csv"
SPLITS = PROCESSED / "splits.csv"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
FIGS = OUTPUTS / "figures"
RESULTS = OUTPUTS / "results"
ACCEPT = OUTPUTS / "acceptance"
EXPERIMENT_LOG = OUTPUTS / "experiment_log.jsonl"
for _d in (IMG_DIR, PROCESSED, MODELS, FIGS, RESULTS, ACCEPT):
    _d.mkdir(parents=True, exist_ok=True)

# ---- preprocessing (NFR-02: ONE function used for training and inference) ----
import os
IMG_SIZE = 224
# Optional colour-constancy mitigation for the lighting shift (AT-03). Applied identically in training AND inference.
# Enable with:  set LEAFLENS_GRAYWORLD=1  (Windows)   /   export LEAFLENS_GRAYWORLD=1  (mac/linux), then re-run steps 01-07.
USE_GRAYWORLD = os.environ.get("LEAFLENS_GRAYWORLD", "0") == "1"
PREPROCESS_VERSION = "v1-exif-rgb-224-bilinear" + ("-grayworld" if USE_GRAYWORLD else "")

# ---- reproducibility ----
SEED = 42

# ---- schema (SRS section 05) ----
REQUIRED_COLUMNS = ["image_id", "plant_species", "label", "capture_device",
                    "location_group", "lighting_group", "annotator", "license"]
# extra columns this project uses: filename, plant_id (grouping key), label_2 (optional 2nd annotator)
GROUP_COL = "plant_id"
HOLDOUT_LIGHTING = "warm"        # lighting condition kept completely out of training (FR-03)

# ---- quality gate thresholds (measured on the 224x224 preprocessed image) ----
BLUR_THRESHOLD = 25.0            # variance of Laplacian below this => blurry
DARK_THRESHOLD = 50.0            # mean gray level below this => too dark
EDGE_THRESHOLD = 60.0            # Sobel magnitude counted as an "edge pixel"
CLUTTER_WARN = 0.20              # fraction of border pixels that are edges => cluttered background
DUP_THUMB_MAD = 0.8             # mean abs gray diff of 16x16 thumbnails <= this => near-duplicate

# ---- confidence / abstention ----
DEFAULT_ABSTAIN = 0.60
TARGET_SELECTIVE_ACC = 0.90      # threshold is tuned on VALIDATION data to reach this accuracy on kept images

SCOPE_NOTICE = (
    "LeafLens is an educational demo. It recognises broad VISUAL categories of leaf appearance "
    "(e.g. healthy-looking, yellowing, spotted, rust-coloured). It is NOT an agricultural diagnosis. "
    "Similar-looking nutrient stress and disease marks can be confused, and one photo can never "
    "prove a disease. Consult a qualified agronomist before acting."
)
