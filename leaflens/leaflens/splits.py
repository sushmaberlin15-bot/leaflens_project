"""Leakage-safe splitting (FR-03, AT-01, CP-2).

Rules
1. Images of the same plant/leaf (GROUP_COL) NEVER cross partitions.
2. All images of the hold-out lighting condition go to `test_shift`; every plant that appears
   there is removed from the other partitions (`dropped_leak_guard`) so plant identity cannot leak.
3. The rest is split plant-level, stratified by label: ~60% train / 20% val / 20% test_iid.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from . import config as C


def make_splits(manifest: pd.DataFrame, holdout_lighting=C.HOLDOUT_LIGHTING,
                group_col=C.GROUP_COL, seed=C.SEED) -> pd.DataFrame:
    df = manifest[~manifest.exclude].copy().reset_index(drop=True)
    df["split"] = ""
    shift = df.lighting_group == holdout_lighting
    shift_groups = set(df.loc[shift, group_col])
    df.loc[shift, "split"] = "test_shift"
    df.loc[~shift & df[group_col].isin(shift_groups), "split"] = "dropped_leak_guard"
    rest = df[df.split == ""]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(sgkf.split(rest, rest.label, rest[group_col]))
    for k, name in ((0, "test_iid"), (1, "val")):
        df.loc[rest.index[folds[k][1]], "split"] = name
    df.loc[df.split == "", "split"] = "train"
    return df


def check_group_integrity(df: pd.DataFrame, group_col=C.GROUP_COL) -> pd.DataFrame:
    """Return groups that appear in more than one real partition (should be empty)."""
    d = df[df.split != "dropped_leak_guard"]
    n = d.groupby(group_col).split.nunique()
    return n[n > 1].reset_index(name="n_partitions")


def naive_image_level_split(manifest: pd.DataFrame, seed=C.SEED) -> pd.DataFrame:
    """The WRONG way (random image-level split) - only used to demonstrate leakage (CP-2)."""
    df = manifest[~manifest.exclude].copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    r = rng.random(len(df))
    df["split"] = np.where(r < 0.6, "train", np.where(r < 0.8, "val", "test_iid"))
    return df
