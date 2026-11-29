"""Automated checks that need no dataset:  pytest -q"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from leaflens import config as C
from leaflens.features import extract_batch, HANDCRAFTED
from leaflens.models import LeafClassifier
from leaflens.predict import predict_image
from leaflens.preprocess import preprocess, load_image, dim_cluttered, warm_cast
from leaflens.quality import assess_quality
from leaflens.splits import make_splits, check_group_integrity


def _leaf(seed=0, size=300):
    rng = np.random.default_rng(seed)
    a = np.full((size, size, 3), 220, np.uint8)
    a[80:220, 60:240] = rng.integers(40, 160, 3)
    a = a + rng.integers(0, 15, a.shape, dtype=np.uint8)
    return Image.fromarray(a)


def _dummy_model():
    imgs = [_leaf(i) for i in range(8)]
    X = extract_batch(HANDCRAFTED, imgs)
    y = ["a", "b"] * 4
    return LeafClassifier("dummy", HANDCRAFTED, LogisticRegression(max_iter=500).fit(X, y), ["a", "b"], abstain_threshold=0.0)


def test_preprocess_is_deterministic_and_fixed_size():          # NFR-02
    im = _leaf()
    a, b = preprocess(im), preprocess(im)
    assert a.size == (C.IMG_SIZE, C.IMG_SIZE) and np.array_equal(np.asarray(a), np.asarray(b))
    assert np.array_equal(np.asarray(preprocess(a)), np.asarray(a))      # idempotent => same path in train & inference


def test_blur_and_dark_detected():
    sharp = preprocess(_leaf())
    from PIL import ImageFilter
    assert not assess_quality(sharp)["blurry"]
    assert assess_quality(preprocess(_leaf().filter(ImageFilter.GaussianBlur(8))))["blurry"]
    assert assess_quality(Image.fromarray((np.asarray(sharp) * 0.1).astype(np.uint8)))["too_dark"]


def test_plant_level_split_has_no_leakage():                    # AT-01
    rng = np.random.default_rng(0)
    rows = []
    for p in range(60):
        for k in range(4):
            rows.append(dict(image_id=f"{p}_{k}", plant_id=f"P{p}", label=["x", "y", "z"][p % 3],
                             lighting_group="warm" if p % 5 == 0 else "daylight", exclude=False))
    s = make_splits(pd.DataFrame(rows), "warm", "plant_id")
    assert len(check_group_integrity(s, "plant_id")) == 0
    assert set(s.split) >= {"train", "val", "test_iid", "test_shift"}
    assert (s[s.split == "test_shift"].lighting_group == "warm").all()
    assert not (s[s.split == "train"].lighting_group == "warm").any()


def test_prediction_abstains_on_unusable_image():              # AT-02 / FR-05
    m = _dummy_model()
    dark = Image.fromarray((np.asarray(preprocess(_leaf())) * 0.1).astype(np.uint8))
    r = predict_image(dark, m)
    assert r["status"] == "abstain" and r["confidence"] is not None and r["reasons"]


def test_bad_file_does_not_crash(tmp_path):                     # FR-05 graceful handling
    p = tmp_path / "x.jpg"; p.write_text("not an image")
    assert predict_image(str(p), _dummy_model())["status"] == "error"
    assert predict_image(str(tmp_path / "missing.jpg"), _dummy_model())["status"] == "error"


def test_simulations_keep_shape():
    im = preprocess(_leaf())
    assert warm_cast(im).size == im.size
    assert dim_cluttered(im, np.random.default_rng(0)).size == im.size
