"""
final_compare.py: Tune and compare logistic regression, XGBoost, and MLP on shared folds.

Writes a text report, the metric tables, per-model figures, and a pickle of everything for 
the later error-overlap analysis and the report.
"""

import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV

import data
import evaluate as ev
from mlp import build_mlp
from models import pos_weight
from tune import tune_logreg_random, tune_xgboost_random, tune_mlp_random, N_ITER, tune_logreg, tune_xgboost


def tune_mlp(X_tr, y_tr, cv, spw):
    grid = {
        "clf__hidden_layers": [(64,), (128, 64), (256, 128)],
        "clf__dropout": [0.2, 0.4],
        "clf__lr": [1e-3, 3e-3],
    }
    gs = GridSearchCV(build_mlp(pos_weight=spw), grid, scoring="average_precision", cv=cv, n_jobs=1, refit=True)
    gs.fit(X_tr, y_tr)
    return gs


def main(random_search=False):
    out = open("final_results.txt", "w")

    def log(*a):
        line = " ".join(str(x) for x in a)
        print(line)
        out.write(line + "\n")
        out.flush()

    X, y, _ = data.load_credit_data(report=False)
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = data.make_split(X, y)
    cv = data.make_cv()
    spw = pos_weight(y_tr)

    if random_search:
        log(f"Random search (N_ITER={N_ITER} per model, 10-fold CV)...")
        log("Tuning logistic regression...")
        rs_lr = tune_logreg_random(X_tr, y_tr, cv)
        log("Tuning XGBoost...")
        rs_xgb = tune_xgboost_random(X_tr, y_tr, cv, spw)
        log("Tuning MLP...")
        rs_mlp = tune_mlp_random(X_tr, y_tr, cv, spw)

        tuned = {
            "Logistic Regression": rs_lr,
            "XGBoost": rs_xgb,
            "MLP": rs_mlp,
        }
    else:
        log("Tuning logistic regression...")
        gs_lr = tune_logreg(X_tr, y_tr, cv)
        log("Tuning XGBoost...")
        gs_xgb = tune_xgboost(X_tr, y_tr, cv, spw)
        log("Tuning MLP...")
        gs_mlp = tune_mlp(X_tr, y_tr, cv, spw)

        tuned = {
            "Logistic Regression": gs_lr,
            "XGBoost": gs_xgb,
            "MLP": gs_mlp,
        }

    metrics_half, metrics_star, cv_rows, probs, tstars = {}, {}, {}, {}, {}
    for name, gs in tuned.items():
        est = gs.best_estimator_
        p = est.predict_proba(X_te)[:, 1]
        probs[name] = p
        m_half = ev.standard_metrics(y_te, p, threshold=0.5)
        _, t_star, _ = ev.cost_threshold_sweep(y_te, p)
        m_star = ev.standard_metrics(y_te, p, threshold=t_star)
        ar = ev.area_ratio(y_te, p)  # Same threshold-free value for both tables
        m_half["area_ratio"] = ar
        m_star["area_ratio"] = ar
        metrics_half[name] = m_half
        metrics_star[name] = m_star
        tstars[name] = t_star
        cv_rows[name] = {"cv_pr_auc_mean": gs.best_score_}
        ev.reliability_curve(y_te, p, label=name,
                             plot_path=f"fig_final_reliability_{name.split()[0].lower()}.png")
        log(f"  {name}: best={gs.best_params_}  CV PR-AUC={gs.best_score_:.4f}  "
            f"test PR-AUC={m_star['pr_auc']:.4f}  t*={t_star:.3f}")

    log("\n" + "=" * 70)
    log("FINAL COMPARISON @ cost-optimal threshold (sorted by PR-AUC)")
    log("=" * 70)
    table = ev.summarize_models(metrics_star)
    log(table.round(4).to_string())

    log("\n@ default 0.5 threshold:")
    log(ev.summarize_models(metrics_half).round(4).to_string())

    # Save results for error analysis and reporting.
    with open("final_results.pkl", "wb") as f:
        pickle.dump({
            "metrics_half": metrics_half, "metrics_star": metrics_star,
            "cv": cv_rows, "probs": probs, "tstars": tstars,
            "best_params": {k: v.best_params_ for k, v in tuned.items()},
            "cv_best": {k: v.best_score_ for k, v in tuned.items()},
            "y_test": np.asarray(y_te), "idx_test": np.asarray(idx_te),
        }, f)
    out.close()


if __name__ == "__main__":
    main()
    open("final_DONE", "w").close()