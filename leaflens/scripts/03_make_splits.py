"""FR-03 / CP-2 / AT-01: plant-level split + separate lighting hold-out."""
import _bootstrap  # noqa
import argparse
from leaflens import config as C
from leaflens.data import load_manifest
from leaflens.splits import make_splits, check_group_integrity
from leaflens.logging_utils import log_experiment

ap = argparse.ArgumentParser()
ap.add_argument("--holdout-lighting", default=C.HOLDOUT_LIGHTING, help="lighting group kept out of training")
ap.add_argument("--group-col", default=C.GROUP_COL, help="plant_id (default) or location_group for location-level shift")
a = ap.parse_args()

m = load_manifest()
if a.holdout_lighting not in set(m.lighting_group):
    raise SystemExit(f"lighting group '{a.holdout_lighting}' not in data: {sorted(m.lighting_group.unique())}")
s = make_splits(m, a.holdout_lighting, a.group_col)
bad = check_group_integrity(s, a.group_col)
s.to_csv(C.SPLITS, index=False)
tab = s.groupby(["split", "label"]).size().unstack(fill_value=0)
print(tab.to_string(), "\n")
print(s.groupby("split")[["lighting_group"]].agg(lambda x: x.value_counts().to_dict()).to_string(), "\n")
print(f"Groups in more than one partition: {len(bad)}  (must be 0)")
(C.RESULTS / "split_summary.md").write_text(
    f"# Split summary\n\nHold-out lighting: **{a.holdout_lighting}**; group key: **{a.group_col}**\n\n{tab.to_markdown()}\n\n"
    f"Groups in >1 partition: **{len(bad)}**\n", encoding="utf-8")
log_experiment("split", holdout=a.holdout_lighting, group_col=a.group_col, seed=C.SEED, leaks=len(bad),
               counts=s.split.value_counts().to_dict())
if len(bad):
    raise SystemExit("LEAKAGE DETECTED")
