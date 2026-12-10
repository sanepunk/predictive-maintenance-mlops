# Predictive Maintenance ML Pipeline

End-to-end MLOps pipeline for machine failure prediction on the **AI4I 2020
Predictive Maintenance Dataset** (UCI, id 601, CC BY 4.0): DVC pipeline stages,
MLflow experiment tracking and model registry, SHAP explainability, pytest
quality gates, FastAPI serving, Docker packaging, and GitHub Actions CI.

![CI](https://github.com/sanepunk/End2EndMLDeployment/actions/workflows/ci.yml/badge.svg)

## 1. Business problem

Unplanned machine stoppages dominate the cost of industrial maintenance. In
predictive maintenance, **a missed failure costs roughly 50x more than a
false alarm** (unscheduled downtime, scrap, cascading damage vs. one
unnecessary inspection). This asymmetry drives every modelling decision below.

**Target**: `Machine failure` (binary, 3.39% positive rate in 10,000 records).
**Unit of analysis**: one machine cycle with air/process temperature [K],
rotational speed [rpm], torque [Nm], tool wear [min], and product quality
type (L/M/H).

## 2. Metric choice (and why not accuracy or ROC-AUC)

With ~3.4% positives, a model that never predicts failure scores 96.6%
accuracy. Therefore:

- **Primary ranking metric: PR-AUC (average precision)** — ROC-AUC is
  optimistically inflated under severe imbalance because the false-positive
  rate grows negligibly in a 96.6% negative class.
- **Operating metric: recall, subject to a precision floor (~0.30)** —
  the decision threshold is tuned on out-of-fold predictions to the lowest
  value that keeps precision above the floor, maximizing recall (missed
  failure ≈ 50x cost of a false alarm).
- A CI quality gate fails the build if test recall drops below the
  configured minimum (`params.yaml: evaluate.min_recall_threshold`).

## 3. Dataset

AI4I 2020 (UCI Machine Learning Repository, CC BY 4.0), 10,000 rows, 14
columns. The five failure-mode labels (TWF, HDF, PWF, OSF, RNF) describe
*why* a machine failed; they are excluded from the features to prevent label
leakage. The 510 KB CSV is committed at `data/raw/ai4i2020.csv` and
version-pinned by DVC and stored in a DVC remote, so the pipeline reproduces
from `dvc pull && dvc repro`.

Source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

## 4. Pipeline

```
dvc repro
```

| Stage | What it does |
|---|---|
| `ingest` | Schema validation (columns, dtypes, no dupes, binary target) -> parquet |
| `preprocess` | Stratified 80/20 split; engineered features; held-out test set |
| `train` | 3 models x 3 imbalance strategies, 5-fold CV, MLflow tracking, model registry |
| `evaluate` | Test-set metrics, confusion matrix, PR curve, SHAP, permutation importance |

**Engineered features** (shared by training and serving, so no train/serve
skew):

- `temp_diff` = process temperature - air temperature (heat dissipation margin)
- `power_kw` = torque x angular speed, in kW (mechanical power through the drive chain)
- `torque_wear_interaction` = torque x tool wear (compound overstrain stress)
- one-hot `type_L / type_M / type_H`

**Class imbalance** (the core comparison — 9 MLflow runs):

| Strategy | How | Trade-off |
|---|---|---|
| none | plain fit | high precision, poor recall on the rare class |
| class weights | `class_weight="balanced"` / `scale_pos_weight` | best recall/precision balance here |
| SMOTE | synthetic minority oversampling **inside training folds only**, via an `imblearn` Pipeline | boosts recall, blurs the decision boundary |

Applying SMOTE before the split would leak synthetic samples into evaluation;
the imblearn pipeline guarantees it only ever resamples the folds passed to
`fit()` (asserted in `tests/test_no_leakage.py`).

## 5. Results (Random Forest, no resampling, selected by CV PR-AUC)

Test set (2,000 held-out rows, 68 failures):

| Metric | Value |
|---|---|
| Recall | 0.941 |
| Precision | 0.291 |
| PR-AUC | 0.896 |
| ROC-AUC | 0.980 |
| Threshold | 0.028 (tuned out-of-fold) |

See `reports/` for the confusion matrix, PR curve, SHAP summary, and
permutation importance. MLflow (SQLite backend) holds all 9 experiment runs
plus the final evaluation run; the winner is registered as
`predictive-maintenance` in the Model Registry.

## 6. Serving

```bash
# locally
python -m uvicorn app.main:app --port 8000

# docker
docker build -t predictive-maintenance .
docker run -p 8000:8000 predictive-maintenance
```

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "air_temperature": 298.1, "process_temperature": 308.6,
  "rotational_speed": 1551, "torque": 42.8,
  "tool_wear": 214, "product_type": "L"
}'
```

FastAPI validates input ranges (422 on out-of-range torque, bad product type,
missing fields) and returns the failure probability plus the tuned-threshold
classification. Interactive docs at `/docs`.

## 7. Tests and CI

```bash
pytest -v
```

- data schema (missing columns, non-binary target, duplicates rejected)
- no leakage (forbidden columns absent; SMOTE inside pipeline; test set
  untouched by resampling; stratified split rates match)
- model quality gate (test recall >= configured minimum)
- API contract (200 on valid input, 422 on invalid)

GitHub Actions (`.github/workflows/ci.yml`): pytest -> `dvc repro` ->
recall gate -> Docker build, on every push and PR.

## 8. Limitations

- The AI4I 2020 data is **synthetic**; failure modes were injected by design,
  which makes them more separable than real sensor noise.
- No temporal validation: a single random split, not a rolling-origin
  evaluation. Real deployments should validate on time-ordered data.
- The decision threshold is tuned on out-of-fold training predictions but on
  the same feature distribution as training; production drift is unmonitored
  (Evidently AI is a natural next step).
- Product ID (serial) is discarded; a real plant could model per-machine
  degradation trajectories with it.

## 9. Reproduce

```bash
git clone <repo>
pip install -r requirements.txt
dvc pull       # fetch the raw dataset from the DVC remote
dvc repro      # full pipeline
pytest -v      # gates
python -m mlflow ui --backend-store-uri sqlite:///mlruns.db   # experiments
```

## License / attribution

Dataset: Matzka, S. (2020), "AI4I 2020 Predictive Maintenance Dataset",
UCI Machine Learning Repository, CC BY 4.0. Code: MIT.
