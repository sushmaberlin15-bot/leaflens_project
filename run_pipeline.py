"""Run the whole project in order.   python run_pipeline.py [--demo] [--skip-transfer]"""
import argparse, subprocess, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--demo", action="store_true", help="first generate the synthetic demo dataset (overwrites data/raw!)")
ap.add_argument("--skip-transfer", action="store_true", help="skip the PyTorch transfer-learning step")
a = ap.parse_args()
S = Path(__file__).parent / "scripts"
steps = (["00_make_demo_data.py"] if a.demo else []) + ["01_build_manifest.py", "02_eda.py", "03_make_splits.py", "04_train_baseline.py"]
if not a.skip_transfer:
    steps += ["05_train_transfer.py"]
steps += ["06_evaluate.py", "07_acceptance_tests.py", "08_leakage_demo.py"]
for s in steps:
    print(f"\n{'=' * 70}\n>>> {s}\n{'=' * 70}", flush=True)
    r = subprocess.run([sys.executable, str(S / s)])
    if r.returncode:
        sys.exit(f"Step {s} failed (exit {r.returncode})")
print("\nDONE. Evidence is in outputs/ ; launch the app with:  streamlit run app/streamlit_app.py")
