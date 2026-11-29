"""FR-01 / T2 / CP-1: image manifest + cleaning log + duplicate, blur, licence and label-uncertainty checks.

Raw files (data/raw/*) are NEVER modified. Output: data/processed/manifest.csv, outputs/results/cleaning_log.csv,
outputs/results/manifest_report.md
"""
import _bootstrap  # noqa
import hashlib
import numpy as np, pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from leaflens import config as C
from leaflens.features import get_features, HANDCRAFTED
from leaflens.logging_utils import log_experiment
from leaflens.preprocess import load_image, ImageLoadError
from leaflens.quality import assess_quality


def thumb(img, size=16):
    """Tiny grayscale thumbnail: robust to resizing / JPEG re-compression (near-duplicate detection)."""
    return np.asarray(img.convert("L").resize((size, size), Image.BOX), dtype=np.float32).ravel()


def main():
    raw = pd.read_csv(C.META_CSV)
    log = []
    miss = [c for c in C.REQUIRED_COLUMNS + ["filename", C.GROUP_COL] if c not in raw.columns]
    if miss:
        raise SystemExit(f"metadata.csv is missing required columns: {miss}")
    df = raw.copy()

    # ---- schema cleaning (documented) ----
    for col in ["label", "label_2", "plant_species", "lighting_group", "location_group", "capture_device"]:
        if col in df:
            new = df[col].astype("string").str.strip().str.lower().str.replace(r"[\s\-]+", "_", regex=True)
            changed = int((new.fillna("") != df[col].astype("string").fillna("")).sum())
            if changed:
                log.append((col, "strip/lowercase/underscore normalisation", changed))
            df[col] = new
    n_ann = int(df.annotator.isna().sum())
    if n_ann:
        log.append(("annotator", "missing -> 'unknown'", n_ann)); df["annotator"] = df.annotator.fillna("unknown")
    log.append(("license", "missing licence -> excluded (CP-1)", int(df.license.isna().sum())))
    log.append(("raw files", "left untouched in data/raw", len(df)))

    # ---- per-image checks ----
    recs, bits = [], []
    for r in df.itertuples():
        p = C.IMG_DIR / r.filename
        rec = {"md5": None, "readable": True}
        try:
            rec["md5"] = hashlib.md5(p.read_bytes()).hexdigest()
            im = load_image(p)
            q = assess_quality(im)
            rec.update(blur_score=q["blur_score"], brightness=q["brightness"], clutter_score=q["clutter_score"],
                       blurry=q["blurry"], too_dark=q["too_dark"], cluttered=q["cluttered"])
            bits.append(thumb(im))
        except (ImageLoadError, FileNotFoundError, OSError):
            rec["readable"] = False
            bits.append(np.full(256, -1000.0, np.float32))
        recs.append(rec)
    df = pd.concat([df, pd.DataFrame(recs)], axis=1)

    # ---- duplicates: exact (md5) and near (thumbnail mean-abs-difference) ----
    from scipy.spatial.distance import cdist
    ham = cdist(np.stack(bits), np.stack(bits), "cityblock") / 256.0   # mean abs gray difference
    dup_of, dup_type = [None] * len(df), [""] * len(df)
    ids = df.image_id.values
    for j in range(len(df)):
        for i in np.where(ham[j, :j] <= C.DUP_THUMB_MAD)[0]:
            if df.readable[i] and df.readable[j]:
                dup_of[j] = ids[i]
                dup_type[j] = "exact" if df.md5[i] == df.md5[j] else "near"
                break
    df["duplicate_of"], df["dup_type"] = dup_of, dup_type
    cross = sum(1 for j, d in enumerate(dup_of) if d and df.plant_id[j] != df.plant_id[df.image_id == d].iloc[0])

    # ---- label uncertainty ----
    df["label_uncertain"] = (df.label_2.notna() & (df.label != df.label_2)) if "label_2" in df else False

    # ---- exclusion reasons (first match wins) ----
    reason = pd.Series("", index=df.index)
    for name, mask in [("unreadable", ~df.readable), ("missing_license", df.license.isna()),
                       ("duplicate", df.duplicate_of.notna()), ("blurry", df.blurry == True),
                       ("too_dark", df.too_dark == True), ("label_disagreement", df.label_uncertain)]:
        reason[(reason == "") & mask] = name
    df["exclude_reason"], df["exclude"] = reason, reason != ""

    # ---- model-based suspect labels (out-of-fold, grouped by plant) ----
    df["label_suspect"] = False
    ok = df[~df.exclude]
    X = get_features(ok, HANDCRAFTED)
    oof = np.zeros((len(ok), ok.label.nunique()))
    for tr, te in GroupKFold(5).split(X, ok.label, ok[C.GROUP_COL]):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], ok.label.values[tr])
        pr = m.predict_proba(X[te])
        oof[te] = pr
    classes = list(m.classes_)
    p_given = oof[np.arange(len(ok)), [classes.index(l) for l in ok.label]]
    df.loc[ok.index, "label_suspect"] = p_given < 0.10

    df.to_csv(C.MANIFEST, index=False)
    pd.DataFrame(log, columns=["field", "action", "rows_affected"]).to_csv(C.RESULTS / "cleaning_log.csv", index=False)

    keep = df[~df.exclude]
    cnt = keep.groupby(["label", "lighting_group"]).size().unstack(fill_value=0)
    rep = ["# Manifest report (FR-01)", "", f"- raw rows: {len(df)}", f"- usable rows: {len(keep)}",
           f"- excluded: {int(df.exclude.sum())}", "", "## Exclusion reasons", "",
           df[df.exclude].exclude_reason.value_counts().to_markdown(), "",
           f"- duplicates found: {int(df.duplicate_of.notna().sum())} (exact {int((df.dup_type == 'exact').sum())}, "
           f"near {int((df.dup_type == 'near').sum())}); cross-plant duplicates (leak risk, removed): {cross}",
           f"- blurry flagged: {int((df.blurry == True).sum())}; too dark: {int((df.too_dark == True).sum())}; "
           f"cluttered background (warning only): {int((df.cluttered == True).sum())}",
           f"- label disagreement (annotator 1 vs 2): {int(df.label_uncertain.sum())}; "
           f"model-suspect labels (kept, flagged): {int(df.label_suspect.sum())}", "",
           "## Usable images per class x lighting", "", cnt.to_markdown(), "",
           f"Minimum images per class: {int(keep.label.value_counts().min())} (SRS target: 150+ where feasible)"]
    (C.RESULTS / "manifest_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
    log_experiment("manifest", rows=len(df), usable=len(keep), excluded=int(df.exclude.sum()))


if __name__ == "__main__":
    main()
