"""Generate a SYNTHETIC demo dataset so the whole pipeline runs without downloads.

!! This is NOT real data. For the graded submission replace it with (a) licensed public leaf datasets and
(b) your own >=15 consented leaf photos under two lighting setups (see data/README.md).
It mimics the problem: 4 classes, plant groups, 3 lighting conditions (warm = unseen device), messy
metadata, duplicates, blurry/dark images and a few label disagreements.
"""
import _bootstrap  # noqa
import argparse, shutil
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFilter
from leaflens import config as C

CLASSES = ["healthy", "nutrient_stress", "leaf_spot", "rust"]
SPECIES = ["tomato", "pepper", "bean"]
LIGHT = {"daylight": ((1.0, 1.0, 1.0), 1.0), "shade": ((0.88, 0.97, 1.1), 0.75), "warm": ((1.25, 1.0, 0.75), 1.0)}
SIZE = 256


def leaf_pts(species, cx, cy, length, ang):
    t = np.linspace(0, 1, 40)
    w = {"tomato": np.sin(np.pi * t) ** 0.8 * 0.45, "pepper": np.sin(np.pi * t) ** 1.4 * 0.33,
         "bean": np.sqrt(np.sin(np.pi * t)) * 0.52}[species]
    xs, ys = (t - 0.5) * length, w * length
    pts = np.vstack([np.stack([xs, -ys], 1), np.stack([xs[::-1], ys[::-1]], 1)])
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return pts @ R.T + np.array([cx, cy]), R


def background(kind, rng):
    if kind == "paper":
        arr = np.full((SIZE, SIZE, 3), rng.integers(215, 250), np.float32)
    elif kind == "soil":
        arr = np.full((SIZE, SIZE, 3), (110, 80, 55), np.float32) + rng.normal(0, 12, (SIZE, SIZE, 3))
    else:  # grass / clutter
        arr = np.full((SIZE, SIZE, 3), (70, 110, 50), np.float32) + rng.normal(0, 25, (SIZE, SIZE, 3))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if kind == "clutter":
        d = ImageDraw.Draw(img)
        for _ in range(45):
            x, y = rng.integers(0, SIZE), rng.integers(0, SIZE)
            d.line([x, y, x + int(rng.integers(-35, 35)), y + int(rng.integers(-35, 35))],
                   fill=tuple(int(c) for c in rng.integers(20, 200, 3)), width=int(rng.integers(1, 4)))
    return img


def render(species, label, plant, rng, jitter=True):
    ang = plant["angle"] + (rng.normal(0, 0.25) if jitter else 0)
    length = plant["length"] * (rng.uniform(0.92, 1.08) if jitter else 1)
    cx, cy = SIZE / 2 + rng.normal(0, 8), SIZE / 2 + rng.normal(0, 8)
    pts, R = leaf_pts(species, cx, cy, length, ang)
    mask = Image.new("L", (SIZE, SIZE), 0)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in pts], fill=255)
    layer = Image.new("RGB", (SIZE, SIZE), tuple(int(c) for c in plant["green"]))
    d = ImageDraw.Draw(layer)
    a, b = R @ np.array([-length / 2, 0]) + [cx, cy], R @ np.array([length / 2, 0]) + [cx, cy]
    vein = tuple(int(c * 0.8 + 40) for c in plant["green"])
    d.line([tuple(a), tuple(b)], fill=vein, width=3)
    for f in np.linspace(-0.3, 0.3, 5):
        for s in (-1, 1):
            p0 = R @ np.array([f * length, 0]) + [cx, cy]
            p1 = R @ np.array([f * length + 0.12 * length, s * 0.3 * length]) + [cx, cy]
            d.line([tuple(p0), tuple(p1)], fill=vein, width=1)
    sev = plant["severity"] * rng.uniform(0.7, 1.2)
    inside = lambda: (lambda x, y: (x, y, mask.getpixel((int(np.clip(x, 0, SIZE - 1)), int(np.clip(y, 0, SIZE - 1)))) > 0))(
        rng.uniform(cx - length / 2, cx + length / 2), rng.uniform(cy - length / 2, cy + length / 2))
    if label == "nutrient_stress":
        yel = Image.new("RGB", (SIZE, SIZE), (205, 190, 70))
        blob = Image.new("L", (SIZE, SIZE), 0)
        bd = ImageDraw.Draw(blob)
        for _ in range(int(4 + 8 * sev)):
            x, y = rng.uniform(cx - length / 2, cx + length / 2), rng.uniform(cy - length / 3, cy + length / 3)
            r = rng.uniform(15, 35)
            bd.ellipse([x - r, y - r, x + r, y + r], fill=int(120 + 100 * sev))
        layer = Image.composite(yel, layer, blob.filter(ImageFilter.GaussianBlur(10)))
    elif label in ("leaf_spot", "rust"):
        d = ImageDraw.Draw(layer)
        n = int((6 + 18 * sev) if label == "leaf_spot" else (12 + 35 * sev))
        for _ in range(n):
            x, y, ok = inside()
            if not ok:
                continue
            if label == "leaf_spot":
                r = rng.uniform(3, 9)
                d.ellipse([x - r - 3, y - r - 3, x + r + 3, y + r + 3], fill=(190, 175, 70))
                d.ellipse([x - r, y - r, x + r, y + r], fill=(95, 60, 35))
            else:
                r = rng.uniform(1.5, 4)
                col = (205, 105, 35) if rng.random() < 0.7 else (150, 70, 25)
                d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    elif rng.random() < 0.15:   # healthy leaves sometimes carry dust specks => hard cases
        d = ImageDraw.Draw(layer)
        for _ in range(4):
            x, y, ok = inside()
            if ok:
                d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(110, 90, 60))
    bg = background(plant["bg"], rng)
    bg.paste(layer, (0, 0), mask)
    return bg


def apply_light(img, light, rng):
    gain, bright = LIGHT[light]
    g = np.array(gain) * rng.uniform(0.95, 1.05, 3) * bright
    arr = np.asarray(img, np.float32) * g + rng.normal(0, 4, (SIZE, SIZE, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def main(n_plants, per_plant, seed):
    rng = np.random.default_rng(seed)
    if C.IMG_DIR.exists():
        shutil.rmtree(C.IMG_DIR)
    C.IMG_DIR.mkdir(parents=True)
    rows, n = [], 0
    bg_by_loc = {"field_A": "soil", "field_B": "clutter", "lab": "paper"}
    for label in CLASSES:
        for k in range(n_plants):
            species = SPECIES[rng.integers(len(SPECIES))]
            loc = ["field_A", "field_B", "lab"][rng.integers(3)]
            green = np.clip(rng.normal([60, 125, 45], [14, 14, 10]), 20, 200)
            plant = {"angle": rng.uniform(0, 2 * np.pi), "length": rng.uniform(150, 190), "green": green,
                     "severity": rng.uniform(0.15, 1.0),
                     "bg": bg_by_loc[loc] if rng.random() < 0.85 else "paper"}
            r = rng.random()
            lights = ["daylight"] * per_plant if r < 0.4 else ["shade"] * per_plant if r < 0.7 else ["warm"] * per_plant
            if rng.random() < 0.10:      # a few plants photographed under 2 lightings (tests the leak guard)
                lights = ["daylight", "warm"] * (per_plant // 2)
            for i, light in enumerate(lights):
                n += 1
                iid = f"IMG{n:05d}"
                img = apply_light(render(species, label, plant, rng), light, rng)
                device = "phoneC" if light == "warm" else ["phoneA", "phoneB"][rng.integers(2)]
                if device == "phoneC":
                    img = img.filter(ImageFilter.GaussianBlur(0.6))
                if rng.random() < 0.025:   # blurry shot
                    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(4, 6)))
                if rng.random() < 0.015:   # very dark shot
                    img = Image.fromarray((np.asarray(img, np.float32) * 0.3).astype(np.uint8))
                img.save(C.IMG_DIR / f"{iid}.jpg", quality=92)
                lab, lab2 = label, label
                if rng.random() < 0.03:    # annotator disagreement / label noise
                    lab = rng.choice([c for c in CLASSES if c != label])
                rows.append(dict(image_id=iid, filename=f"{iid}.jpg", plant_id=f"P{label[:3]}{k:03d}",
                                 plant_species=species, label=lab, label_2=lab2, capture_device=device,
                                 location_group=loc, lighting_group=light,
                                 annotator=rng.choice(["ann1", "ann2"]), license="CC0-synthetic"))
    df = pd.DataFrame(rows)
    # exact + near duplicates
    for src in df.sample(6, random_state=seed).itertuples():
        n += 1; iid = f"IMG{n:05d}"
        shutil.copy(C.IMG_DIR / src.filename, C.IMG_DIR / f"{iid}.jpg")
        df.loc[len(df)] = {**df.loc[src.Index].to_dict(), "image_id": iid, "filename": f"{iid}.jpg"}
    for src in df.sample(4, random_state=seed + 1).itertuples():
        n += 1; iid = f"IMG{n:05d}"
        im = Image.open(C.IMG_DIR / src.filename)
        im.resize((250, 250)).save(C.IMG_DIR / f"{iid}.jpg", quality=60)
        df.loc[len(df)] = {**df.loc[src.Index].to_dict(), "image_id": iid, "filename": f"{iid}.jpg"}
    # messy metadata (to be cleaned in manifest step; raw file stays as is)
    m = df.sample(frac=0.04, random_state=seed).index
    df.loc[m, "label"] = df.loc[m, "label"].str.replace("_", " ").str.title()
    df.loc[df.sample(frac=0.02, random_state=seed + 2).index, "annotator"] = np.nan
    df.loc[df.sample(3, random_state=seed + 3).index, "license"] = np.nan
    df.loc[df.sample(frac=0.02, random_state=seed + 4).index, "lighting_group"] += " "
    df.to_csv(C.META_CSV, index=False)
    print(f"Wrote {len(df)} synthetic images -> {C.IMG_DIR}\nMetadata -> {C.META_CSV}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plants-per-class", type=int, default=42)
    ap.add_argument("--images-per-plant", type=int, default=4)
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()
    main(a.plants_per_class, a.images_per_plant, a.seed)
