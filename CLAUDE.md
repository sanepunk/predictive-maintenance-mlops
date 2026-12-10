# CLAUDE.md — Predictive Maintenance ML Pipeline (AI4I 2020)

Guidance for AI coding agents (Claude Code, Kiro, etc.) working in this repository.

## Python Interpreter

**Always use this interpreter (existing venv, do not create a new one):**

```
C:\vscode\.mlflow\Scripts\python.exe
```

Run tools through it, e.g. `C:\vscode\.mlflow\Scripts\python.exe -m pip install -r requirements.txt`
or `C:\vscode\.mlflow\Scripts\python.exe -m pytest`. When installing packages, use `-m pip`, never a bare `pip`.

## Project Purpose

End-to-end MLOps pipeline on the AI4I 2020 Predictive Maintenance dataset (UCI, CC BY 4.0, 10,000 rows).
Predicts `Machine failure` (binary, ~3.4% positive rate) from air/process temperature, rotational speed,
torque, tool wear, and product type. Aimed at industrial data science roles (Michelin-style predictive
maintenance), so the metric story matters: a missed failure costs ~50x a false alarm, so we optimize
**recall subject to a precision floor**, report **PR-AUC** (not ROC-AUC, which is misleading under
severe class imbalance), and document every method trade-off.

## Stack (pinned in requirements.txt, verified co-installable on Python 3.12.8)

- DVC — pipeline + data versioning
- MLflow — experiment tracking (local SQLite backend, `mlruns.db` + `mlruns/`) and Model Registry
- scikit-learn, XGBoost, imbalanced-learn — models + imbalance handling
- SHAP — TreeExplainer on the final model only
- FastAPI + uvicorn — serving
- pytest — tests
- GitHub Actions — CI

## Repository Layout

```
data/raw/ai4i2020.csv        # DVC-tracked (stored in the DVC remote, not git)
data/processed/              # DVC outputs (train/test parquet, preprocessor.pkl)
src/                         # ingest.py, features.py, preprocess.py, train.py, evaluate.py
models/                      # best_model.pkl (DVC-tracked)
reports/                     # metrics.json, confusion_matrix.png, pr_curve.png, shap_summary.png
app/                         # main.py, schemas.py, model_loader.py (FastAPI)
tests/                       # pytest suite
dvc.yaml, params.yaml        # pipeline stages and parameters
Makefile                     # convenience targets
Dockerfile, .dockerignore
.github/workflows/ci.yml      # CI: pytest -> dvc repro -> docker build
```

## Pipeline (dvc.yaml stages)

```
ingest -> preprocess -> train -> evaluate
```

1. **ingest**: read `data/raw/ai4i2020.csv`, validate schema (columns, dtypes, no duplicates,
   target binary), write cleaned output.
2. **preprocess**: feature engineering, stratified 80/20 split, fit + save preprocessor.
3. **train**: 3 models (Logistic Regression, Random Forest, XGBoost) × 3 imbalance strategies
   (none, class weights, SMOTE) with 5-fold stratified CV; 9 MLflow runs; best by PR-AUC subject
   to recall threshold from `params.yaml`; registered as `predictive-maintenance` in Production.
4. **evaluate**: confusion matrix, PR curve, permutation importance (all models), SHAP (final
   model only), metrics.json.

## Hard Rules (do not violate)

- **No leakage**: the failure-mode columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`), `Machine failure`
  itself, `UDI`, and `Product ID` must never appear in the feature matrix. They are targets/labels
  or identifiers, not predictors.
- **SMOTE only inside training folds**, via an `imblearn.pipeline.Pipeline`, never applied before
  the train/test split.
- **No hardcoded paths or hyperparameters.** Read them from `params.yaml` and config; use paths
  relative to the repo root.
- **Reproducibility**: the full pipeline must run via `dvc pull && dvc repro`;
  the raw data lives in the DVC remote, never in git.
- Feature engineering (must match between training and serving, lives in `src/features.py`):
  `temp_diff = process_temp - air_temp`, `power = torque × rotational_speed (rad/s → kW)`,
  one-hot encode `Type` (L/M/H).
- MLflow tracking URI is local SQLite (`sqlite:///mlruns.db`); never point it at a remote server
  by default.

## How to Run

```powershell
# install deps
C:\vscode\.mlflow\Scripts\python.exe -m pip install -r requirements.txt

# full pipeline
dvc pull
dvc repro

# experiments UI
C:\vscode\.mlflow\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlruns.db

# serve
C:\vscode\.mlflow\Scripts\python.exe -m uvicorn app.main:app --port 8000

# tests
C:\vscode\.mlflow\Scripts\python.exe -m pytest

# docker
docker build -t predictive-maintenance:latest .
docker run -p 8000:8000 predictive-maintenance:latest
```

## Testing Conventions

Tests live in `tests/`, plain pytest. Key suites: data schema validation, no-leakage feature
check, stratified split check, minimum recall threshold, FastAPI contract tests (200/422).
CI runs: pytest → `dvc repro` → docker build.

## Style

Type hints on public functions, docstrings on modules, small pure functions in `src/` so they
are importable and testable. Keep notebook exploration out of the pipeline path.
