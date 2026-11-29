# 🍃 LeafLens Under Changing Light (ML-08)

A Python project that trains a leaf-image classifier 🌿 and tests whether it still works when the camera 📷, lighting 💡 and background change. It builds an image manifest (duplicates, blur, label uncertainty), splits data by plant so the same leaf never appears in both training and test, trains a simple baseline and a transfer-learning model 🤖, and reports per-class recall, confusion matrices and calibrated confidence 📊. A Streamlit app lets you upload a leaf photo and shows a quality warning, the prediction, and abstains when the image is poor.

> ⚠️ This is an educational demo. It is **not** an agricultural diagnosis.

## 📁 Project structure

```
leaflens_project/
├── leaflens/            # Core package (preprocessing, quality checks, features, splits, models, metrics)
├── scripts/             # Numbered pipeline steps 00-09, CLI, dataset importer
├── app/
│   └── streamlit_app.py # Image upload app
├── tests/               # Automated tests
├── data/
│   ├── raw/             # Images + metadata.csv (never modified)
│   └── processed/       # manifest.csv, splits.csv
├── models/              # Trained models (best_model.joblib)
├── outputs/             # Results tables, figures, acceptance-test evidence
├── docs/                # SRS, report, data sources, checkpoints
├── run_pipeline.py      # Runs every step in order
├── requirements.txt
├── environment.yml
└── README.md
```

## 🧰 Requirements

- 🐍 Python 3.10+
- 📦 Python packages:
  - `numpy`, `pandas`, `scipy`
  - `scikit-learn`, `scikit-image`
  - `matplotlib`, `pillow`, `joblib`
  - `streamlit` (web app)
  - `torch`, `torchvision` (only for the transfer-learning step)

Install the dependencies:

```
pip install -r requirements.txt
```

## ▶️ How to run

🚀 Run the whole pipeline with the built-in demo data:

```
python run_pipeline.py --demo --skip-transfer
```

Remove `--skip-transfer` once PyTorch is installed. To use your own images 🖼️, put them under `data/raw/` with a `metadata.csv` (or use `scripts/import_public_dataset.py`) and run:

```
python run_pipeline.py
```

🌐 Start the web app:

```
streamlit run app/streamlit_app.py
```

🔍 Predict one image from the command line:

```
python scripts/predict_cli.py path/to/leaf.jpg
```

🧪 Run the tests:

```
python -m pytest -q tests
```

## 🔄 Pipeline steps

| Step | Script | What it does |
|------|--------|--------------|
| 1️⃣ | `01_build_manifest.py` | Cleans metadata, finds duplicates, blurry/dark images, label uncertainty |
| 2️⃣ | `02_eda.py` | Missing values and distribution figures |
| 3️⃣ | `03_make_splits.py` | Plant-level split + separate lighting hold-out |
| 4️⃣ | `04_train_baseline.py` | Majority class, Logistic Regression, Random Forest |
| 5️⃣ | `05_train_transfer.py` | MobileNetV3 / ResNet18 features + classifier |
| 6️⃣ | `06_evaluate.py` | Recall, confusion matrix, calibration, abstention |
| 7️⃣ | `07_acceptance_tests.py` | AT-01, AT-02, AT-03 evidence |
| 8️⃣ | `08_leakage_demo.py` | Shows why image-level splitting leaks |
| 9️⃣ | `09_build_report.py` | Builds `docs/final_report.pdf` |

## 📈 Output

Results are written to `outputs/`:

- 📄 `results/results_table.csv` - metrics for every model
- 🎯 `results/per_class_recall.csv` - recall per class
- 🖼️ `figures/` - confusion matrices, reliability and coverage plots, error examples
- ✅ `acceptance/` - logs for AT-01 to AT-03

## 📝 Notes

- 🔒 Images are processed in memory only; nothing is uploaded or stored.
- 🌗 Performance drops on unseen lighting/devices, so the app abstains on blurry, dark or low-confidence images.
- 🧬 The demo dataset is synthetic. Use licensed or consented leaf photos for real results.

## 👩‍💻 Author

B. Sushma - Indra Ganesan College of Engineering, Trichy (B.Tech AI&DS)
