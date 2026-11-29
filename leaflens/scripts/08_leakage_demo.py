"""CP-2 evidence: why a plant-level split is forced. Compares a (wrong) random IMAGE-level split with the group split."""
import _bootstrap  # noqa
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from leaflens import config as C
from leaflens.data import load_manifest, load_splits
from leaflens.features import get_features, HANDCRAFTED
from leaflens.splits import naive_image_level_split, check_group_integrity
from leaflens.logging_utils import log_experiment

m = load_manifest()
naive = naive_image_level_split(m)
group = load_splits()
rows = []
for name, s in (("image-level (leaky)", naive), ("plant-level (correct)", group[group.split != "dropped_leak_guard"])):
    tr, te = s[s.split == "train"], s[s.split == "test_iid"]
    clf = RandomForestClassifier(300, class_weight="balanced_subsample", n_jobs=-1, random_state=C.SEED)
    clf.fit(get_features(tr, HANDCRAFTED), tr.label)
    f1 = f1_score(te.label, clf.predict(get_features(te, HANDCRAFTED)), average="macro")
    rows.append({"split_type": name, "macro_f1": round(f1, 3), "plants_in_both_train_and_test": len(
        set(tr[C.GROUP_COL]) & set(te[C.GROUP_COL])), "n_test": len(te)})
out = pd.DataFrame(rows)
out.to_csv(C.RESULTS / "leakage_demo.csv", index=False)
print(out.to_string(index=False))
print("\nThe leaky split reports a higher score only because the same plant is in train and test.")
log_experiment("leakage_demo", results=rows)
