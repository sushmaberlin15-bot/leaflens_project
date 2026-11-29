# LeafLens Under Changing Light (ML-08)

Leaf-image classifier that stays honest when **camera, lighting and background change**: it reports per-class recall,
a confusion matrix, calibrated confidence and **abstains** on poor images. Built to the Cybernaut ML-08 SRS (`docs/SRS.pdf`).

> **Educational demo - not an agricultural diagnosis.** One photo can never prove a disease (NFR-03).

## 1. Run it in VS Code (5 minutes)

```bash
# open the folder in VS Code:  File > Open Folder > leaflens
python -m venv .venv
.venv\Scripts\activate          # Windows        (mac/linux: source .venv/bin/activate)
pip install -r requirements.txt # torch is only needed for step 05 (transfer learning)

python run_pipeline.py --demo   # generate demo data + run EVERYTHING (add --skip-transfer if torch is not installed)
streamlit run app/streamlit_app.py   # the upload UI (FR-05)
python -m pytest -q tests            # automated tests
```
Select the `.venv` interpreter in VS Code (Ctrl+Shift+P > *Python: Select Interpreter*). Ready-made Run/Debug
configurations are in `.vscode/launch.json`.

`--demo` creates a **synthetic** dataset (`scripts/00_make_demo_data.py`) so the pipeline works instantly.
**For submission you must use real data** - see section 3.

## 2. Pipeline (run order)

| Step | Script | SRS | Output |
|---|---|---|---|
| 0 | `00_make_demo_data.py` (demo only) | - | `data/raw/images`, `data/raw/metadata.csv` |
| 1 | `01_build_manifest.py` | FR-01, T2 | `data/processed/manifest.csv`, cleaning log, duplicate/blur/dark/licence/label-uncertainty report |
| 2 | `02_eda.py` | T3 | missing values, 3 labelled figures, leakage-risk notes |
| 3 | `03_make_splits.py` | FR-03, CP-2, AT-01 | plant-level split + separate lighting hold-out (`splits.csv`) |
| 4 | `04_train_baseline.py` | FR-02, CP-3 | majority-class, hand-crafted features + LogReg / RandomForest, colour-aug variant |
| 5 | `05_train_transfer.py` | FR-02 | frozen MobileNetV3/ResNet18 features + LogReg head (needs `torch`, downloads weights once) |
| 6 | `06_evaluate.py` | FR-04, T5, CP-4 | recall, confusion matrices, ECE/reliability, abstention curve, accuracy by device/lighting/location, error examples, **shift report** |
| 7 | `07_acceptance_tests.py` | AT-01/02/03 | logs + figures in `outputs/acceptance/` |
| 8 | `08_leakage_demo.py` | CP-2 | image-level vs plant-level split comparison |
| - | `predict_cli.py`, `app/streamlit_app.py` | FR-05, T6 | CLI / web UI with quality warning, confidence, abstention, scope notice |
| - | `check_submission.py` | Sect. 13 | tick-list of mandatory files |

Mentor-supplied image for AT-02/CP-5: `python scripts/07_acceptance_tests.py --mentor-image their_photo.jpg`

## 3. Use REAL data (required)

1. **Public data**: download a *licensed* leaf dataset (3-5 classes, 150+ images/class). Put it in `my_dataset/<class>/*.jpg`, then
   `python scripts/import_public_dataset.py --src my_dataset --license "<exact licence>" --source-url "<url>" --species tomato`
   (public data has no plant id, so near-identical photos are grouped automatically - check it and document it).
2. **Your own photos** (SRS section 08): >= 15 *new, non-personal, consented* leaves per group under **two lighting setups**.
   Same `<class>/` layout; import with `--append --lighting daylight` and `--append --lighting warm --device phoneB`.
   Keep ONE plant/leaf = ONE `plant_id` (edit `metadata.csv` if you photograph the same leaf repeatedly). Fill `docs/photo_permissions.csv`.
3. Set the hold-out in `leaflens/config.py` (`HOLDOUT_LIGHTING`) or ask your mentor for the withheld device/location, then:
   `python run_pipeline.py`
4. Re-check thresholds in `leaflens/config.py` (`BLUR_THRESHOLD`, `DARK_THRESHOLD`, ...) against the distributions printed by
   steps 1-2 - they were calibrated on the synthetic data.

Minimum `metadata.csv` columns: `image_id, filename, plant_id, plant_species, label, capture_device, location_group, lighting_group, annotator, license`
(optional: `label_2` second annotator to measure label uncertainty).

## 4. What the demo results show (synthetic data, seed 42)

`outputs/results/results_table.md` - e.g. the best baseline (RandomForest on colour/texture features):
macro-F1 ~0.93 on plant-held-out images of the *training* lighting, but only ~0.41 on the unseen *warm/new-device* set.
A random image-level split would have reported ~0.99 (leakage). Gray-world white balance (`LEAFLENS_GRAYWORLD=1`, re-run steps 1-7)
lifted the shift score to ~0.71 in our test; colour-cast augmentation helped the linear model on *simulated* warm images but
not on the real hold-out. Your real numbers will differ - report them honestly with the discussion of mitigations (AT-03).

Known limitations (put in report section 7): the tree model is **over-confident under shift** (dim images still get
high confidence - the quality gate, not the probability, catches them); temperature calibration is fitted on training-lighting
validation data only, so it cannot fix confidence under unseen lighting; the 4 demo classes are synthetic.

## 5. Project layout
```
leaflens/        shared package: config, preprocess (NFR-02), quality, features, splits, models, metrics, plots, predict
scripts/         numbered pipeline steps, CLI, dataset importer, submission checker
app/             Streamlit upload UI
tests/           pytest checks (preprocessing parity, leak-free split, abstention, bad-file handling)
data/raw         raw records - never modified by code
data/processed   manifest, splits, feature cache
models/          trained models, best_model.joblib, model_card.json
outputs/         results tables, figures, acceptance evidence, experiment_log.jsonl
docs/            SRS.pdf, T1 definition + traceability, data sources, checkpoints, journal, AI disclosure, report template
```

## 6. Honesty rules from the SRS
You must be able to reproduce and explain all code (AI-assisted work is fine if disclosed in `docs/ai_usage_disclosure.md`).
Do not submit the synthetic demo results as your own data result.
