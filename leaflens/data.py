import pandas as pd
from . import config as C
from .preprocess import load_image


def load_manifest() -> pd.DataFrame:
    if not C.MANIFEST.exists():
        raise FileNotFoundError("manifest.csv not found - run scripts/01_build_manifest.py first")
    return pd.read_csv(C.MANIFEST)


def load_splits() -> pd.DataFrame:
    if not C.SPLITS.exists():
        raise FileNotFoundError("splits.csv not found - run scripts/03_make_splits.py first")
    return pd.read_csv(C.SPLITS)


def load_images(df):
    return [load_image(C.IMG_DIR / f) for f in df.filename]
