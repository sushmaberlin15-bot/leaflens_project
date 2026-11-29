# T1 - Definition (one page)  - edit with your team's wording

**Use-case.** A small educational crop-advisory demo: a student/farmer uploads one leaf photo and sees a *visual category*
with a confidence value, or a clear "cannot answer" when the photo is poor.

**Decision user.** Student / extension trainer using it as a learning aid. Not a replacement for an agronomist.

**Target / output.** One of 3-5 visual classes (demo: `healthy`, `nutrient_stress`, `leaf_spot`, `rust`) + confidence +
status `ok | abstain | error` + quality warnings.

**Exclusions.** No disease diagnosis or treatment advice (NFR-03); no multi-leaf / whole-field images; no personal imagery;
no cloud upload (NFR-01).

**Success.** Useful under a *different lighting/device/background* than training (domain shift), measured by macro-F1 and
per-class recall on a hold-out lighting set, with calibrated confidence and abstention.

## Requirement traceability

| Req | Implementation | Evidence / test |
|---|---|---|
| FR-01 manifest, duplicates, blur, label uncertainty | `scripts/01_build_manifest.py`, `leaflens/quality.py` | `data/processed/manifest.csv`, `outputs/results/manifest_report.md`, `cleaning_log.csv` |
| FR-02 baseline + transfer candidate | `04_train_baseline.py` (hand-crafted features + LR/RF), `05_train_transfer.py` (frozen CNN + LR) | `results_table.csv`, `experiment_log.jsonl` |
| FR-03 plant/location split + separate lighting eval | `leaflens/splits.py`, `03_make_splits.py` | `split_summary.md`, AT-01, `08_leakage_demo.py` |
| FR-04 per-class recall, confusion matrix, calibration, abstention | `06_evaluate.py`, `leaflens/metrics.py` | `per_class_recall.csv`, `figures/cm_*.png`, `reliability_best.png`, `coverage_best.png` |
| FR-05 upload + quality warning + scope notice | `app/streamlit_app.py`, `scripts/predict_cli.py`, `leaflens/predict.py` | screenshots of the app |
| NFR-01 no upload/cloud without permission | in-memory only, consent checkbox, no network code | code review + app screenshot |
| NFR-02 identical, documented preprocessing | single `leaflens/preprocess.py`, version string in model | `tests/test_core.py::test_preprocess_*` |
| NFR-03 no disease certainty from one photo | abstention, scope notice, disclaimer in every output | app/CLI output |
| AT-01 same leaf, multiple photos, one partition | `07_acceptance_tests.py` | `outputs/acceptance/AT-01_plants.csv` |
| AT-02 dim, cluttered image | quality gate + confidence + abstention | `AT-02_dim_cluttered.csv`, `AT-02_examples.png` |
| AT-03 warmer device colours | per-capture-condition comparison + mitigations | `AT-03_capture_condition.csv` |
