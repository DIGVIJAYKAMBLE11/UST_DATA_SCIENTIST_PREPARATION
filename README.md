# ML Pipeline — Senior Data Scientist Portfolio

> End-to-end machine learning project demonstrating 5+ years of data science expertise across classical ML, deep learning (CNN, RNN, Transformers), production pipelines, and software engineering best practices.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Skills Demonstrated](#skills-demonstrated)
- [Datasets Used](#datasets-used)
- [Architecture](#architecture)
- [Getting Started](#getting-started)
- [Notebooks](#notebooks)
- [Pipeline Usage](#pipeline-usage)
- [API Deployment](#api-deployment)
- [Testing](#testing)
- [SQL Queries](#sql-queries)
- [MLOps](#mlops)

---

## Overview

This repository is a full production-grade ML platform covering every responsibility listed in the data scientist role:

| Job Requirement | Implementation |
|---|---|
| Design & deploy ML/AI models | `src/models/` — classical ML + CNN, RNN, Transformer |
| End-to-end ML pipelines | `src/pipeline/` — training + inference orchestration |
| Deep learning (CNN, RNN, Transformer) | `src/models/deep_learning/` |
| Statistical analysis & feature engineering | `src/features/`, Notebook 01-02 |
| SQL for data extraction | `sql/` — 3 comprehensive SQL files |
| Software engineering best practices | Modular src/, unit tests, git, CI-ready |
| Model monitoring & drift detection | `src/evaluation/metrics.py` — PSI, drift |
| Production deployment | `deployment/` — FastAPI + Docker |

---

## Project Structure

```
UST_DATA_SCIENTIST_PREPARATION/
│
├── src/                          # Production Python package
│   ├── data/
│   │   ├── ingestion.py          # Multi-source data loading (CSV, Parquet, SQL, sklearn)
│   │   └── preprocessing.py      # Stateful preprocessing (imputation, scaling, outliers)
│   │
│   ├── features/
│   │   ├── feature_engineering.py  # Polynomial, datetime, lag, rolling, target encoding
│   │   └── feature_selection.py    # Ensemble selection (variance, univariate, LASSO, tree, RFECV)
│   │
│   ├── models/
│   │   ├── classical_ml.py         # LogReg, RF, GBM, XGBoost, LightGBM + Optuna tuning
│   │   └── deep_learning/
│   │       ├── cnn_model.py        # Custom CNN + ResNet/EfficientNet transfer learning
│   │       ├── rnn_model.py        # Bi-LSTM/GRU with Bahdanau attention
│   │       └── transformer_model.py # Scratch Transformer + DistilBERT fine-tuning
│   │
│   ├── evaluation/
│   │   └── metrics.py             # Classification/regression metrics, fairness, PSI drift
│   │
│   ├── pipeline/
│   │   ├── training_pipeline.py   # Full orchestration with MLflow logging
│   │   └── inference_pipeline.py  # Production serving with monitoring
│   │
│   └── utils/
│       ├── logger.py              # Loguru-based structured logging
│       └── config.py             # YAML config + env-var override
│
├── notebooks/                    # 6 Jupyter notebooks (EDA → Transformers)
├── sql/                          # 3 SQL files (extraction, features, monitoring)
├── tests/                        # pytest unit & integration tests
├── configs/                      # YAML configuration files
├── deployment/                   # FastAPI app + Dockerfile + docker-compose
├── data/                         # Data directories (raw/processed/external)
├── reports/figures/              # Generated visualisations
├── requirements.txt
├── setup.py
└── Makefile
```

---

## Skills Demonstrated

### Machine Learning & AI

| Technique | File | Details |
|---|---|---|
| Logistic Regression | `src/models/classical_ml.py` | L1/L2, calibration |
| Random Forest | `src/models/classical_ml.py` | Feature importance, OOB |
| Gradient Boosting | `src/models/classical_ml.py` | Early stopping, staged predict |
| XGBoost | `src/models/classical_ml.py` | histogram method, eval metric |
| LightGBM | `src/models/classical_ml.py` | leaf-wise growth |
| Stacking Ensemble | `src/models/classical_ml.py` | Multi-level stacking |
| CNN (Custom) | `src/models/deep_learning/cnn_model.py` | ConvBlock, GAP, BatchNorm |
| ResNet / EfficientNet | `src/models/deep_learning/cnn_model.py` | Transfer learning, fine-tuning |
| Bi-LSTM + Attention | `src/models/deep_learning/rnn_model.py` | Bahdanau attention, packed sequences |
| GRU | `src/models/deep_learning/rnn_model.py` | Variable-length sequences |
| Transformer (scratch) | `src/models/deep_learning/transformer_model.py` | Pre-LN, sinusoidal PE |
| DistilBERT fine-tuning | `src/models/deep_learning/transformer_model.py` | HuggingFace Trainer API |

### Feature Engineering

| Technique | File |
|---|---|
| Polynomial & interaction features | `feature_engineering.py` |
| Datetime decomposition | `feature_engineering.py` |
| Target encoding (smoothed) | `feature_engineering.py` |
| Yeo-Johnson power transform | `feature_engineering.py` |
| Lag & rolling window features | `feature_engineering.py` |
| IQR / Z-score outlier handling | `preprocessing.py` |
| KNN imputation | `preprocessing.py` |

### Feature Selection (Ensemble Voting)

- Variance threshold
- Univariate (ANOVA F, mutual information)
- L1/Lasso regularisation
- Tree-based importance
- RFECV (recursive feature elimination)
- Correlation pruning

### Evaluation & Monitoring

- ROC-AUC, PR-AUC, F1 (macro/weighted), precision/recall
- Optimal threshold selection (F1 / Youden J)
- Calibration curves (reliability diagrams)
- Fairness metrics (demographic parity)
- **Population Stability Index (PSI)** — production drift detection
- Feature-level drift reporting

### Software Engineering

- **Modular design**: every module follows single-responsibility principle
- **Type hints**: full PEP-484 annotations
- **Docstrings**: NumPy/Google style throughout
- **Unit tests**: pytest with fixtures, parametrisation, mocking
- **Configuration management**: YAML + env-var override
- **Logging**: structured loguru with file rotation
- **CI-ready**: `Makefile` with lint, format, test targets
- **Version control**: `.gitignore`, meaningful commits
- **Packaging**: `setup.py` with extras_require

---

## Datasets Used

| Dataset | Source | Task | Notebook |
|---|---|---|---|
| **Titanic** | seaborn built-in | Binary classification | 01, 02 |
| **Breast Cancer** | sklearn built-in | Binary classification | 03 |
| **California Housing** | sklearn built-in | Regression | Pipeline |
| **Fashion-MNIST** | torchvision | 10-class image classification | 04 |
| **IMDB Reviews** | Keras datasets | Binary sentiment analysis | 05 |
| **SST-2 (GLUE)** | HuggingFace datasets | Sentiment classification | 06 |

All datasets are open-source and download automatically — no Kaggle credentials needed.

---

## Architecture

```
Raw Data
    │
    ▼
DataIngestionPipeline          ← CSV, Parquet, SQL, sklearn, Keras
    │
    ▼
DataPreprocessor               ← Missing value handling, outlier capping, scaling
    │
    ▼
FeatureEngineer               ← Domain features, interactions, lags, power transforms
    │
    ▼
FeatureSelector (Ensemble)    ← Variance + Univariate + LASSO + Tree + RFECV
    │
    ├──► ClassicalMLTrainer   ← LogReg / RF / GBM / XGBoost / LightGBM + Optuna
    ├──► CNNClassifier        ← Custom CNN / ResNet / EfficientNet (image tasks)
    ├──► RNNSentimentClassifier ← Bi-LSTM / GRU with Attention (text tasks)
    └──► TransformerTextClassifier ← DistilBERT / BERT fine-tuning (NLP tasks)
              │
              ▼
         ModelEvaluator       ← Metrics, calibration, fairness, PSI drift
              │
              ▼
         MLflow Tracking       ← Experiment logging, artifact registry
              │
              ▼
     InferencePipeline         ← Load artifacts → validate → predict → monitor
              │
              ▼
         FastAPI REST API      ← /predict, /predict/batch, /health, /info
              │
              ▼
          Docker Container     ← Multi-stage build, health checks, non-root user
```

---

## Getting Started

### 1. Clone and install

```bash
git clone <repo-url>
cd UST_DATA_SCIENTIST_PREPARATION
pip install -e ".[dev,dl]"
# or
make install
```

### 2. Run the full training pipeline

```bash
python -m src.pipeline.training_pipeline --config configs/pipeline_config.yaml
# or
make train
```

The pipeline will:
- Load breast_cancer dataset (sklearn built-in)
- Preprocess → engineer features → select features
- Benchmark Logistic, Random Forest, GBM, XGBoost, LightGBM
- Save the best model to `artifacts/best_model.joblib`
- Log metrics to MLflow

### 3. Run inference

```bash
python -m src.pipeline.inference_pipeline \
    --config configs/pipeline_config.yaml \
    --artifacts artifacts \
    --input data/raw/new_data.csv \
    --output predictions.csv \
    --proba
```

---

## Notebooks

| # | Notebook | Key Topics |
|---|---|---|
| 01 | `01_EDA_Statistical_Analysis.ipynb` | Titanic EDA, descriptive stats, hypothesis tests (Shapiro-Wilk, Mann-Whitney, Chi-squared), correlation heatmap |
| 02 | `02_Feature_Engineering.ipynb` | Domain feature creation, target encoding, binning, preprocessing pipeline, feature selection |
| 03 | `03_Classical_ML_Models.ipynb` | Model benchmark, 5-fold CV, ROC curves, threshold optimisation, feature importance |
| 04 | `04_Deep_Learning_CNN.ipynb` | Fashion-MNIST, custom CNN, training curves, confusion matrix, architecture comparison |
| 05 | `05_RNN_LSTM_Sentiment_Analysis.ipynb` | IMDB, Bi-LSTM, Bahdanau attention, GRU comparison, training history |
| 06 | `06_Transformer_NLP.ipynb` | Custom Transformer from scratch, DistilBERT fine-tuning, attention visualisation, positional encoding |

Launch notebooks:
```bash
jupyter notebook notebooks/
```

---

## API Deployment

### Local development

```bash
uvicorn deployment.api.app:app --host 0.0.0.0 --port 8000 --reload
```

### Docker

```bash
make docker-build
make docker-run
# API available at http://localhost:8000
# Docs: http://localhost:8000/docs
```

### API Endpoints

```
GET  /health           → Liveness probe
GET  /info             → Model metadata
POST /predict          → Single observation prediction
POST /predict/batch    → Batch predictions (up to 10,000 rows)
```

#### Example request

```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"features": {"mean radius": 14.0, "mean texture": 19.5, "mean perimeter": 91.0}}'
```

---

## Testing

```bash
# All tests
make test

# Fast tests only (exclude slow integration tests)
make test-fast

# With coverage report
pytest tests/ --cov=src --cov-report=html
open htmlcov/index.html
```

Test structure:
- `test_data_ingestion.py` — 15+ tests covering all ingestion paths
- `test_feature_engineering.py` — 25+ tests for preprocessing, FE, selection
- `test_models.py` — 20+ tests for classical ML + evaluation
- `test_pipeline.py` — Integration tests (marked `@pytest.mark.slow`)

---

## SQL Queries

| File | Contents |
|---|---|
| `sql/01_data_extraction.sql` | Customer churn population extraction with transactional aggregates, tenure, recency, online ratio |
| `sql/02_feature_engineering.sql` | Rolling/window features, RFM scoring, product affinity matrix |
| `sql/03_analysis_queries.sql` | EDA queries, missing value audit, model monitoring over time, PSI in SQL, top-segment lift |

---

## MLOps

### MLflow Integration

```bash
# Start MLflow UI
mlflow ui --backend-store-uri mlruns/
# Open http://localhost:5000
```

The training pipeline automatically logs:
- Model parameters and hyperparameters
- Test-set metrics (accuracy, ROC-AUC, F1)
- Best model as a registered artifact

### Model Monitoring

```python
from src.evaluation.metrics import ModelEvaluator

# Detect score distribution shift (PSI)
psi = ModelEvaluator.population_stability_index(train_scores, prod_scores)
# PSI < 0.10 → stable, 0.10–0.25 → monitor, > 0.25 → retrain

# Detect feature drift
drift_report = ModelEvaluator.feature_drift_report(train_df, prod_df)
```

---

## Configuration

All behaviour is controlled via YAML files in `configs/`:

```yaml
# configs/pipeline_config.yaml
pipeline:
  task: classification
  random_state: 42

data:
  source: sklearn
  dataset_name: breast_cancer

preprocessing:
  scaler: robust
  outlier_method: iqr

features:
  selection_methods: [variance, univariate, tree]

models:
  candidates: [logistic, random_forest, gradient_boosting, xgboost, lightgbm]
```

Override any setting via environment variable:
```bash
export PIPELINE_TASK=regression
export DATA_SOURCE=csv
export DATA_FILEPATH=data/raw/train.csv
```

---

## Code Quality

```bash
make lint      # flake8 + mypy
make format    # black + isort
```

---

## License

MIT License — free to use for learning and portfolio purposes.
