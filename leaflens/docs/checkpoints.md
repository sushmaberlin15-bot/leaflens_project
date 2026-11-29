# Mentor checkpoints (Section 11) - what to show at each

| CP | Show | Where |
|---|---|---|
| CP-1 | licences, grouping, label reliability | `docs/data_sources.md`, `photo_permissions.csv`, `manifest_report.md` (label disagreement, suspect labels) |
| CP-2 | plant-level split forced | `split_summary.md`, `leakage_demo.csv`, AT-01 |
| CP-3 | comparison with simple baseline | `results_table.csv` (majority_class, baseline_lr/rf, transfer_*) |
| CP-4 | error cases across cameras and lights | `accuracy_by_subset.csv`, `errors_test_shift.csv`, `error_examples_*.png` |
| CP-5 | brand-new image with motion blur / clutter | `python scripts/predict_cli.py new.jpg` and the app |

Log every change you make after feedback in `docs/experiment_journal.md`.
