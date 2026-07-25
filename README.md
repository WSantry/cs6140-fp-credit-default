# Do Gradient-Boosted Trees Still Beat Neural and Linear Models on Tabular Data?

A controlled three-way comparison (L2 logistic regression vs. XGBoost vs. a dropout+batch-norm MLP)
on the UCI *Default of Credit Card Clients* dataset, under a shared preprocessing pipeline, shared
stratified folds, and one model-agnostic evaluation harness. Primary metric: PR-AUC. Adds
cost-based threshold selection, calibration analysis, TreeSHAP interpretability, and a cross-model
error-overlap study.

**Headline result (test set):** XGBoost 0.563 PR-AUC > MLP 0.540 > Logistic Regression 0.504.
Trees win, but only modestly over a fairly tuned MLP; both clearly beat the linear baseline.

## Setup
```
pip install -r requirements.txt
```

## Run order
| step | command | produces |
|------|---------|----------|
| 1 | `python data.py` | load + clean + diagnostic report + self-tests |
| 2 | `python preprocess.py` | preprocessing self-tests |
| 3 | `python evaluate.py` | evaluation-harness smoke test + figures |
| 4 | `python models.py` | LR + XGBoost baseline comparison |
| 5 | `python tune.py` | grid search on shared folds |
| 6 | `python final_compare.py` | tuned three-way comparison + `final_results.pkl` |
| 7 | `python analysis.py` | gain/SHAP/coefficients, error overlap, comparison figures |
| 8 | `python eda.py` | dataset EDA figures |
| 9 | `python demo.py` | live per-client scoring demo |

All randomness is seeded (`random_state = 0`); the split and folds are frozen in `data.py`.
Set `N_SPLITS` in `data.py` (10 = final protocol, 5 = fast development).

## Data
UCI Default of Credit Card Clients (30,000 rows, 23 features, 22.1% default). Loaded from a raw-CSV
mirror; see `data.py`.
