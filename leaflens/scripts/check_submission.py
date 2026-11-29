"""Section 13 checklist: reports which mandatory submission artifacts exist."""
import _bootstrap  # noqa
from leaflens import config as C
R = C.ROOT
items = {
    "SRS.pdf": R / "docs" / "SRS.pdf", "final_report.pdf (you write it from docs/final_report_template.md)": R / "docs" / "final_report.pdf",
    "README.md": R / "README.md", "requirements.txt": R / "requirements.txt", "environment.yml": R / "environment.yml",
    "source code": R / "leaflens", "data/source manifest": C.MANIFEST, "photo permission/licence manifest": R / "docs" / "photo_permissions.csv",
    "grouping script": R / "leaflens" / "splits.py", "shift report": C.RESULTS / "shift_report.csv",
    "results table": C.RESULTS / "results_table.csv", "example errors": C.FIGS / "error_examples_test_shift.png",
    "acceptance-test evidence": C.ACCEPT / "acceptance_summary.json", "inference app": R / "app" / "streamlit_app.py",
    "saved model": C.MODELS / "best_model.joblib", "experiment journal": C.EXPERIMENT_LOG,
    "3-5 min demo video (record yourself)": R / "docs" / "demo.mp4",
}
for k, p in items.items():
    print(f"[{'x' if p.exists() else ' '}] {k}")
