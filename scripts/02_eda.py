"""T3: EDA + validity checks (missing values, distributions, outliers, grouping, time ordering, leakage risks)."""
import _bootstrap  # noqa
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from leaflens import config as C
from leaflens.data import load_manifest
from leaflens.plots import image_grid
from leaflens.preprocess import load_image
from leaflens.logging_utils import log_experiment

df = load_manifest()
keep = df[~df.exclude]

# 1) missing values
miss = df.isna().sum().rename("missing").to_frame()
miss["pct"] = (miss.missing / len(df) * 100).round(2)
miss.to_csv(C.RESULTS / "eda_missing_values.csv")

# 2) Figure 1: class balance by lighting
fig, ax = plt.subplots(figsize=(6, 4))
keep.groupby(["label", "lighting_group"]).size().unstack(fill_value=0).plot.bar(stacked=True, ax=ax)
ax.set_title("Fig 1. Images per class by lighting group"); ax.set_ylabel("images")
fig.tight_layout(); fig.savefig(C.FIGS / "eda_fig1_class_by_lighting.png", dpi=140); plt.close(fig)

# 3) Figure 2: sharpness / brightness distributions by lighting (shows the domain shift)
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for lg, g in keep.groupby("lighting_group"):
    axs[0].hist(g.brightness, bins=20, alpha=0.5, label=lg)
    axs[1].hist(np.log10(g.blur_score + 1), bins=20, alpha=0.5, label=lg)
axs[0].set_title("Fig 2a. Brightness by lighting"); axs[1].set_title("Fig 2b. log10 sharpness by lighting")
axs[0].legend(); fig.tight_layout(); fig.savefig(C.FIGS / "eda_fig2_quality_by_lighting.png", dpi=140); plt.close(fig)

# 4) Figure 3: mean colour per lighting group (colour cast = covariate shift)
cols = {}
for lg, g in keep.groupby("lighting_group"):
    arr = [np.asarray(load_image(C.IMG_DIR / f), np.float32).reshape(-1, 3).mean(0) for f in g.filename.head(60)]
    cols[lg] = np.mean(arr, 0)
fig, ax = plt.subplots(figsize=(5, 4))
pd.DataFrame(cols, index=list("RGB")).T.plot.bar(ax=ax, color=["r", "g", "b"])
ax.set_title("Fig 3. Mean RGB per lighting group"); fig.tight_layout()
fig.savefig(C.FIGS / "eda_fig3_mean_rgb.png", dpi=140); plt.close(fig)

# 5) sample grid
ims, ts = [], []
for (lab, lg), g in keep.groupby(["label", "lighting_group"]):
    r = g.iloc[0]; ims.append(load_image(C.IMG_DIR / r.filename)); ts.append(f"{lab} | {lg}")
image_grid(ims, ts, C.FIGS / "eda_samples.png", cols=3)

# 6) outliers + grouping + leakage notes
q1, q3 = keep.blur_score.quantile([.25, .75]); iqr = q3 - q1
out = keep[(keep.blur_score > q3 + 3 * iqr)]
per_plant = keep.groupby(C.GROUP_COL).size()
multi_light = keep.groupby(C.GROUP_COL).lighting_group.nunique()
notes = f"""# EDA notes (T3)
- Rows: {len(df)} raw, {len(keep)} usable. Missing values: see eda_missing_values.csv.
- Class counts: {keep.label.value_counts().to_dict()}
- Images per plant: min {per_plant.min()}, median {per_plant.median():.0f}, max {per_plant.max()} -> multiple photos of the same leaf
  exist, so a RANDOM IMAGE-LEVEL SPLIT WOULD LEAK. Splits are made by `{C.GROUP_COL}`.
- Plants photographed under more than one lighting: {(multi_light > 1).sum()} -> leak guard needed for the lighting hold-out.
- Sharpness outliers (> Q3+3*IQR): {len(out)} images (very sharp / high-texture backgrounds), kept.
- Time ordering: no capture timestamp column in the schema; if you add `capture_time`, split chronologically per plant.
- Target/feature leakage risks:
  * background and device are correlated with class in small data (e.g. `location_group` vs label) - check Fig 1 / cross-tab below;
  * lighting group is correlated with device (the 'warm' group is a different phone) - shift = device + colour cast together;
  * duplicates/near-duplicates across plants were removed in the manifest step.
## Class x location cross-tab
{pd.crosstab(keep.label, keep.location_group).to_markdown()}
## Class x device cross-tab
{pd.crosstab(keep.label, keep.capture_device).to_markdown()}
"""
(C.RESULTS / "eda_notes.md").write_text(notes, encoding="utf-8")
print(notes)
log_experiment("eda", usable=len(keep))
