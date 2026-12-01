# Advanced framework-backed ML engine

## Included frameworks

The optional ML environment is declared in `requirements-ml.txt`:

- scikit-learn: Extra Trees, Random Forest and Histogram Gradient Boosting candidates.
- XGBoost: gradient-boosted tree candidate.
- LightGBM: efficient gradient-boosted tree candidate.
- CatBoost: gradient-boosted categorical-capable candidate.

TensorFlow and PyTorch are intentionally not added in this phase. They are general deep-learning frameworks, not automatic accuracy upgrades for this structured tabular dataset. We can add a neural-network experiment later if the data volume and walk-forward evidence justify the runtime and packaging cost.

## Runtime integration

`ai_prediction_engine.py` is the unified orchestration facade; `framework_ml_engine.py` trains framework candidates for 1X2, Over 1.5/2.5/3.5, BTTS Yes, total corners and home/away corner lines. It uses the same 62-feature pre-match schema as the local model. Competition goal rates and outcome frequencies are included as additional features, computed only from matches before the fixture date. Corner labels are included only when both teams' observed corner counts are present. Missing optional packages are reported and do not prevent the desktop app from opening. Predictions are averaged across successfully trained framework candidates.

The app attaches these results to match-analysis diagnostics under the experimental framework candidate sections and displays supported tree-model feature-importance rankings for explainability. They are deliberately **not blended into production probabilities yet**. The established Poisson/form/Elo/local-ML engine remains the live baseline until a chronological walk-forward comparison demonstrates improvement on identical fixtures.

## Install

For a full local framework environment:

```powershell
python -m pip install -r requirements-ml.txt
```

The Windows Actions packaging workflow installs the full ML requirements and collects the framework runtime files into the executable.

## Promotion requirements

Before framework predictions can affect live probabilities, the chronological walk-forward audit now trains and scores the framework candidates alongside the existing model. It compares both the framework-only 1X2 candidate and a conservative 25% framework blend, plus separate market candidates. It freezes each model for an entire calendar day and adds that day's labels only after every fixture for that date has been forecast. The audit reports paired Brier score and log-loss comparisons for 1X2, goals, BTTS and corner markets. `model_governance.py` requires at least 500 paired fixtures, at least 95% candidate coverage, at least 0.5% relative improvement in both Brier score and log loss, paired 95% confidence intervals below zero for both score deltas, and no more than a one-percentage-point accuracy regression. The current production engine remains champion unless those conditions are met. When a later audit qualifies a candidate, its decision is saved with the historical-data snapshot; live promotion is allowed only while the historical database still matches that snapshot. No audit or tests have been run in this implementation phase.
