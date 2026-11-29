"""Turn a folder-per-class public dataset into data/raw/metadata.csv (+ copies images).

    python scripts/import_public_dataset.py --src path/to/dataset --license "CC0-1.0" --source-url "https://..." \
           --species tomato --device dataset --lighting studio --location public

Expected layout:  src/<class_name>/*.jpg   (3-5 classes recommended, 150+ images per class).
Public datasets usually have NO plant id, so near-identical photos of the same leaf are grouped automatically
(thumbnail distance, union-find). CHECK the grouping manually and document it (CP-1).
Own photos: put them in the same layout and rerun with --lighting daylight / --lighting warm and --append.
"""
import _bootstrap  # noqa
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from scipy.spatial.distance import cdist
from leaflens import config as C
from leaflens.preprocess import load_image

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--license", required=True, help="exact licence, e.g. CC0-1.0 / CC-BY-4.0 / own-consented")
ap.add_argument("--source-url", default="")
ap.add_argument("--species", default="unknown")
ap.add_argument("--device", default="dataset")
ap.add_argument("--lighting", default="studio")
ap.add_argument("--location", default="public")
ap.add_argument("--annotator", default="dataset_authors")
ap.add_argument("--max-per-class", type=int, default=400)
ap.add_argument("--group-thresh", type=float, default=12.0, help="thumbnail distance for 'same leaf' grouping")
ap.add_argument("--append", action="store_true")
ap.add_argument("--prefix", default="PUB")
a = ap.parse_args()

src = [(d.name, f) for d in sorted(Path(a.src).iterdir()) if d.is_dir()
       for f in sorted(d.glob("*")) if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
rows = []
count = {}
existing = pd.read_csv(C.META_CSV) if (a.append and C.META_CSV.exists()) else pd.DataFrame()
start = len(existing)
for cls, f in src:
    if count.get(cls, 0) >= a.max_per_class:
        continue
    count[cls] = count.get(cls, 0) + 1
    iid = f"{a.prefix}{start + len(rows) + 1:05d}"
    Image.open(f).convert("RGB").save(C.IMG_DIR / f"{iid}.jpg", quality=95)
    rows.append(dict(image_id=iid, filename=f"{iid}.jpg", plant_id="", plant_species=a.species, label=cls,
                     label_2="", capture_device=a.device, location_group=a.location, lighting_group=a.lighting,
                     annotator=a.annotator, license=a.license, source_url=a.source_url, original_name=f.name))
if not rows:
    raise SystemExit(f"No images found under {a.src}/<class_name>/*.jpg|png")
df = pd.DataFrame(rows)
T = np.stack([np.asarray(load_image(C.IMG_DIR / f).convert("L").resize((16, 16)), np.float32).ravel() for f in df.filename])
D = cdist(T, T, "cityblock") / 256 * 10      # scaled distance
parent = list(range(len(df)))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i
for i in range(len(df)):
    for j in np.where((D[i] <= a.group_thresh / 10) & (df.label.values == df.label[i]))[0]:
        if j > i:
            parent[find(j)] = find(i)
df["plant_id"] = [f"{a.prefix}G{find(i):05d}" for i in range(len(df))]
out = pd.concat([existing, df], ignore_index=True)
out.to_csv(C.META_CSV, index=False)
print(f"Imported {len(df)} images in {df.plant_id.nunique()} groups -> {C.META_CSV}")
print(df.label.value_counts().to_string())
