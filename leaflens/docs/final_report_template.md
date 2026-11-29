# Final report (mandatory format, Section 12) - export to final_report.pdf

## 1. Cover & abstract
Project ML-08 "LeafLens Under Changing Light" | Team/Student IDs: ___ | Mentor: ___
Abstract (150-200 words): problem, data, methods, key numbers (IID vs shift macro-F1), limitation, conclusion.

## 2. Problem & objectives
Local context, measurable outcomes (FR-01..05), scope & exclusions, stakeholders. (reuse docs/T1_definition.md)

## 3. Literature & sources
>= 3 references (e.g. Hughes & Salathe 2015 PlantVillage; Howard et al. 2019 MobileNetV3; Guo et al. 2017 calibration;
Koh et al. 2021 WILDS distribution shift). Dataset licence/permission statement (docs/data_sources.md).

## 4. Data & EDA
Schema, cleaning log (`cleaning_log.csv`), missingness (`eda_missing_values.csv`), statistics, 3 labelled figures
(`figures/eda_fig1..3`).

## 5. Design & methods
Architecture diagram (data -> manifest -> grouped split -> features/CNN -> calibration -> abstention -> app),
train/val/test/shift strategy, baseline vs transfer rationale.

## 6. Results & experiments
`results_table.md`, shift report, per-class recall, confusion matrices, calibration (ECE, reliability), coverage curve,
3 error examples (`figures/error_examples_*.png`), acceptance logs (`outputs/acceptance/`).

## 7. Safety & limitations
Privacy (NFR-01), preprocessing parity (NFR-02), no disease certainty (NFR-03), failure modes, overconfidence under shift.

## 8. Conclusion & appendix
Practical findings, future improvements, file list, screenshots, repo link.
