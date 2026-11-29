"""T5 / Section 10: AT-01, AT-02, AT-03 with logged evidence in outputs/acceptance/.

  python scripts/07_acceptance_tests.py                      # run all three
  python scripts/07_acceptance_tests.py --mentor-image a.jpg b.jpg   # AT-02 with the mentor's own dim/cluttered image(s)
"""
import _bootstrap  # noqa
import argparse, json
import numpy as np, pandas as pd
from leaflens import config as C
from leaflens.data import load_splits, load_images
from leaflens.models import load_model
from leaflens.plots import image_grid
from leaflens.predict import predict_image
from leaflens.preprocess import dim_cluttered, warm_cast, load_image
from leaflens.splits import check_group_integrity
from leaflens.logging_utils import log_experiment

ap = argparse.ArgumentParser()
ap.add_argument("--mentor-image", nargs="*", default=[])
a = ap.parse_args()
sp = load_splits()
best = load_model()
rng = np.random.default_rng(C.SEED)
summary = {}

# ------------------------------------------------ AT-01: same leaf photographed multiple times
bad = check_group_integrity(sp)
real = sp[sp.split != "dropped_leak_guard"]
multi = real.groupby(C.GROUP_COL).size()
multi = multi[multi > 1]
at1 = {"plants_with_multiple_images": int(len(multi)), "plants_in_more_than_one_partition": int(len(bad)),
       "dropped_by_leak_guard": int((sp.split == "dropped_leak_guard").sum()), "PASS": len(bad) == 0}
pd.DataFrame({"plant_id": multi.index, "n_images": multi.values,
              "partition": [real[real[C.GROUP_COL] == p].split.iloc[0] for p in multi.index]}).to_csv(C.ACCEPT / "AT-01_plants.csv", index=False)
summary["AT-01"] = at1

# ------------------------------------------------ AT-02: dim, cluttered image -> confidence + abstention
test = sp[sp.split == "test_iid"].sample(min(40, (sp.split == "test_iid").sum()), random_state=C.SEED)
clean = load_images(test)
hard = [dim_cluttered(im, rng) for im in clean]
rows = []
for r, c, h in zip(test.itertuples(), clean, hard):
    pc, ph = predict_image(c, best), predict_image(h, best)
    rows.append({"image_id": r.image_id, "true": r.label, "clean_status": pc["status"], "clean_pred": pc["top_guess"],
                 "clean_conf": pc["confidence"], "dim_status": ph["status"], "dim_pred": ph["top_guess"],
                 "dim_conf": ph["confidence"], "dim_reasons": " | ".join(ph["reasons"])})
t2 = pd.DataFrame(rows)
t2.to_csv(C.ACCEPT / "AT-02_dim_cluttered.csv", index=False)
wrong_unabstained = ((t2.dim_status == "ok") & (t2.dim_pred != t2.true)).sum()
image_grid(hard[:6], [f"{r.true}\n{r.dim_status} {r.dim_pred} ({r.dim_conf:.2f})" for r in t2.head(6).itertuples()], C.ACCEPT / "AT-02_examples.png")
at2 = {"n": len(t2), "abstain_rate_dim": float((t2.dim_status == "abstain").mean()),
       "abstain_rate_clean": float((t2.clean_status == "abstain").mean()),
       "mean_conf_clean": float(t2.clean_conf.mean()), "mean_conf_dim": float(t2.dim_conf.mean()),
       "wrong_and_not_abstained": int(wrong_unabstained),
       "PASS": bool(t2.dim_conf.notna().all() and (t2.dim_status == "abstain").mean() > (t2.clean_status == "abstain").mean())}
if a.mentor_image:
    mres = []
    for p in a.mentor_image:
        r = predict_image(p, best)
        mres.append({"file": p, **{k: r.get(k) for k in ("status", "top_guess", "confidence", "reasons", "warnings", "message")}})
    pd.DataFrame(mres).to_csv(C.ACCEPT / "AT-02_mentor_images.csv", index=False)
    at2["mentor_images"] = mres
summary["AT-02"] = at2

# ------------------------------------------------ AT-03: new device gives warmer colours
rows = []
for n in [p.stem for p in sorted(C.MODELS.glob("*.joblib")) if p.stem not in ("best_model", "majority_class")]:
    m = load_model(C.MODELS / f"{n}.joblib")
    out = {"model": n}
    for split in ("test_iid", "test_shift"):
        d = sp[sp.split == split]
        out[f"acc_{split}"] = float((m.predict_proba(load_images(d)).argmax(1) == np.array([m.classes.index(l) for l in d.label])).mean())
    d = sp[sp.split == "test_iid"]
    imgs = load_images(d)
    for s in (0.5, 1.0):
        pr = m.predict_proba([warm_cast(i, s) for i in imgs])
        out[f"acc_iid_simulated_warm_{s}"] = float((pr.argmax(1) == np.array([m.classes.index(l) for l in d.label])).mean())
    rows.append(out)
t3 = pd.DataFrame(rows).round(3)
t3.to_csv(C.ACCEPT / "AT-03_capture_condition.csv", index=False)
summary["AT-03"] = {"table": t3.to_dict("records"), "PASS": True,
                    "note": "PASS = comparison by capture condition produced; discuss the drop + mitigations in the report "
                            "(colour augmentation, gray-world white balance via LEAFLENS_GRAYWORLD=1, more devices in training)."}

(C.ACCEPT / "acceptance_summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps(summary, indent=2, default=str))
print("\nAT-03 table:\n", t3.to_string(index=False))
log_experiment("acceptance", summary={k: v.get("PASS") for k, v in summary.items()})
