# Advanced framework-backed ML engine

## Included frameworks

The optional ML environment is declared in `requirements-ml.txt`:

- scikit-learn: Extra Trees, Random Forest and Histogram Gradient Boosting candidates.
- XGBoost: gradient-boosted tree candidate.
- LightGBM: efficient gradient-boosted tree candidate.
- CatBoost: gradient-boosted categorical-capable candidate.

TensorFlow and PyTorch are intentionally not added in this phase. They are general deep-learning frameworks, not automatic accuracy upgrades for this structured tabular dataset. We can add a neural-network experiment later if the data volume and walk-forward evidence justify the runtime and packaging cost.

## Runtime integration

`framework_ml_engine.py` trains the available classifiers from the existing historical training records and the same pre-match feature schema used by the local model. Missing optional packages are reported and do not prevent the desktop app from opening. Predictions are averaged across successfully trained framework candidates.

The app attaches the framework ensemble to match-analysis model diagnostics as `framework_ml_candidate`. It is deliberately **not blended into production probabilities yet**. The established Poisson/form/Elo/local-ML engine remains the live baseline until a later chronological walk-forward comparison demonstrates improvement on identical fixtures.

## Install

For a full local framework environment:

```powershell
python -m pip install -r requirements-ml.txt
```

The Windows Actions packaging workflow installs the full ML requirements and collects the framework runtime files into the executable.

## Promotion requirements

Before framework predictions can affect live probabilities, the deferred audit must compare each candidate and the candidate ensemble on identical chronological fixtures, with same-day leakage protection. Compare Brier score, log loss, calibration, coverage and market-specific performance. Keep the existing engine as fallback and promote only candidates that improve the agreed out-of-sample criteria.
