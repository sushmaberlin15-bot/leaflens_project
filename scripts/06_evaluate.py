"""FR-04 / T5 / CP-3 / CP-4: per-class recall, confusion matrices, calibration, abstention, shift report.

Model selection uses VALIDATION macro-F1 only (test sets are never used to choose anything).
The abstention threshold is tuned on VALIDATION data, then frozen into models/best_model.joblib.
"""
import _bootstrap  # noqa
import json
import numpy as np, pandas as pd
from leaflens import config as C
from leaflens.data import load_splits, load_images
from leaflens.features import get_features
from leaflens.metrics import summarize, coverage_curve, tune_threshold
from leaflens.models import load_model
from leaflens.plots import confusion_png, reliability_png, coverage_png, recall_bars, image_grid
from leaflens.logging_utils import log_experiment

sp = load_splits()
names = [p.stem for p in sorted(C.MODELS.glob("*.joblib")) if p.stem != "best_model"]
models = {n: load_model(C.MODELS / f"{n}.joblib") for n in names}
if not models:
    raise SystemExit("No trained models found - run scripts/04_train_baseline.py first")

# ---- model selection + threshold tuning on VAL only ----
val = sp[sp.split == "val"]
best_name = max((n for n in models if n != "majority_class"), key=lambda n: models[n].meta["val_macro_f1"])
for n, m in models.items():
    pv = m.proba_from_features(get_features(val, m.extractor))
    m.abstain_threshold = tune_threshold(val.label.values, pv, m.classes, C.TARGET_SELECTIVE_ACC, default=C.DEFAULT_ABSTAIN)
    m.save()
best = models[best_name]
import joblib
joblib.dump(best, C.MODELS / "best_model.joblib")
(C.MODELS / "model_card.json").write_text(json.dumps(
    {"best_model": best_name, "version": best.version, "extractor": best.extractor, "classes": best.classes,
     "temperature": best.temperature, "abstain_threshold": best.abstain_threshold, "val_macro_f1": best.meta["val_macro_f1"],
     "preprocess": C.PREPROCESS_VERSION, "holdout_lighting": C.HOLDOUT_LIGHTING,
     "selection_rule": "highest validation macro-F1 (test sets not used)"}, indent=2))
print(f"Best model (by validation macro-F1): {best_name}  abstain threshold={best.abstain_threshold:.2f}\n")

# ---- evaluate everything on val / test_iid / test_shift ----
rows, rec_rows, group_rows = [], [], []
rel_c, cov_c = {}, {}
for n, m in models.items():
    for split in ("val", "test_iid", "test_shift"):
        d = sp[sp.split == split]
        X = get_features(d, m.extractor)
        p = m.proba_from_features(X)
        s, rec, cm, pred, conf, rel = summarize(d.label.values, p, m.classes, m.abstain_threshold)
        raw_ece = summarize(d.label.values, m.proba_from_features(X, calibrated=False), m.classes, m.abstain_threshold)[0]["ece"]
        rows.append({"model": n, "split": split, **s, "ece_uncalibrated": raw_ece, "threshold": m.abstain_threshold})
        rec_rows += [{"model": n, "split": split, "class": c, "recall": r} for c, r in rec.items()]
        d = d.assign(pred=pred, conf=conf, correct=(pred == d.label.values))
        for col in ("lighting_group", "capture_device", "location_group", "plant_species"):
            for k, g in d.groupby(col):
                group_rows.append({"model": n, "split": split, "by": col, "group": k, "n": len(g), "accuracy": g.correct.mean()})
        if n != "majority_class":
            confusion_png(cm, m.classes, f"{n} | {split}", C.FIGS / f"cm_{n}_{split}.png")
            if split in ("test_iid", "test_shift"):
                rel_c[f"{n}|{split}"] = rel
                cov_c[f"{n}|{split}"] = coverage_curve(d.label.values, p, m.classes)
        if n == best_name and split in ("test_iid", "test_shift"):
            err = d[~d.correct].sort_values("conf", ascending=False)
            err.to_csv(C.RESULTS / f"errors_{split}.csv", index=False)
            top = err.head(3)       # report needs 3 error examples
            if len(top):
                image_grid(load_images(top), [f"{r.label} -> {r.pred} ({r.conf:.2f})\n{r.lighting_group}/{r.capture_device}/{r.location_group}"
                                              for r in top.itertuples()], C.FIGS / f"error_examples_{split}.png")

res = pd.DataFrame(rows)
res.round(4).to_csv(C.RESULTS / "results_table.csv", index=False)
pd.DataFrame(rec_rows).round(4).to_csv(C.RESULTS / "per_class_recall.csv", index=False)
pd.DataFrame(group_rows).round(4).to_csv(C.RESULTS / "accuracy_by_subset.csv", index=False)

# shift report
piv = res.pivot(index="model", columns="split", values="macro_f1")
piv["drop_iid_to_shift"] = piv.test_iid - piv.test_shift
piv.round(3).to_csv(C.RESULTS / "shift_report.csv")
reliability_png({k: v for k, v in rel_c.items() if k.startswith(best_name)}, C.FIGS / "reliability_best.png")
coverage_png({k: v for k, v in cov_c.items() if k.startswith(best_name)}, C.FIGS / "coverage_best.png")
rr = pd.DataFrame(rec_rows)
recall_bars({s: dict(zip(g["class"], g.recall)) for s, g in rr[(rr.model == best_name) & rr.split.isin(["test_iid", "test_shift"])].groupby("split")},
            best.classes, C.FIGS / "recall_best.png")

pd.set_option("display.width", 200)
print(res[["model", "split", "n", "accuracy", "macro_f1", "ece", "coverage_at_thr", "sel_acc_at_thr"]].round(3).to_string(index=False))
print("\nShift report (macro-F1):\n", piv.round(3).to_string())
(C.RESULTS / "results_table.md").write_text(res.round(3).to_markdown(index=False), encoding="utf-8")
log_experiment("evaluate", best_model=best_name, threshold=best.abstain_threshold,
               results=res[["model", "split", "accuracy", "macro_f1"]].round(4).to_dict("records"))
