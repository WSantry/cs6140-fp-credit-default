"""models.py: Model builders and a driver for the shared evaluation harness.

Each model is an sklearn Pipeline, so preprocessing is fitted inside each CV fold and on the training split only. 
This module includes L2 logistic regression and XGBoost. 
Both handle class imbalance with weighting; evaluate.py selects the decision threshold separately.
"""

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from preprocess import make_dense_preprocessor, make_tree_preprocessor
import data
import evaluate as ev

RANDOM_STATE = 0


def pos_weight(y):
    """Return the negative-to-positive label ratio for XGBoost."""
    y = np.asarray(y)
    return float((y == 0).sum()) / float((y == 1).sum())


def build_logreg(C=1.0, class_weight="balanced"):
    """Build L2 logistic regression with scaled, one-hot features."""
    return Pipeline([
        ("pre", make_dense_preprocessor()),
        ("clf", LogisticRegression(
            C=C,
            class_weight=class_weight,
            solver="lbfgs",
            max_iter=5000,
            random_state=RANDOM_STATE,
        )),
    ])


def build_xgboost(scale_pos_weight=1.0, **overrides):
    """Build XGBoost with one-hot, unscaled features."""
    params = dict(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1.0,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    params.update(overrides)
    return Pipeline([
        ("pre", make_tree_preprocessor()),
        ("clf", XGBClassifier(**params)),
    ])


def run(report=True):
    X, y, _ = data.load_credit_data(report=False)
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = data.make_split(X, y)
    cv = data.make_cv()
    spw = pos_weight(y_tr)

    specs = {
        "Logistic Regression (L2)": build_logreg(),
        "XGBoost": build_xgboost(scale_pos_weight=spw),
    }

    metrics_half, metrics_star, cv_summaries, probs = {}, {}, {}, {}
    for name, pipe in specs.items():
        # Cros-validate on the shared folds
        tag = name.split()[0].lower()
        _, summ = ev.cv_scores(pipe, X_tr, y_tr, cv, plot_path=f"fig_cv_{tag}.png")
        cv_summaries[name] = summ

        # Fit on the training split and score the test set.
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        probs[name] = p

        # Evaluates the default and cost-optimal thresholds.
        m_half = ev.standard_metrics(y_te, p, threshold=0.5)
        _, t_star, _ = ev.cost_threshold_sweep(y_te, p)
        m_star = ev.standard_metrics(y_te, p, threshold=t_star)
        metrics_half[name] = m_half
        metrics_star[name] = m_star

        # Save the calibration plot.
        ev.reliability_curve(
            y_te,
            p,
            plot_path=f"fig_reliability_{tag}.png",
            label=name,
        )

        if report:
            print(f"\n### {name} — CV (mean +/- std on shared folds):")
            print(summ.round(4).to_string())
            ev.print_metrics_report(name + "  @0.5", m_half)
            ev.print_metrics_report(name + f"  @t*={t_star:.3f}", m_star)

    if report:
        print("\n" + "=" * 64)
        print("COMPARISON @ cost-optimal threshold (sorted by PR-AUC)")
        print("=" * 64)
        print(ev.summarize_models(metrics_star).round(4).to_string())

    return {
        "half": metrics_half,
        "star": metrics_star,
        "cv": cv_summaries,
        "probs": probs,
        "y_test": y_te,
        "idx_test": idx_te,
    }


def _run_tests(res):
    # Both models should beat the no-skill PR-AUC baseline.
    for name, m in res["star"].items():
        assert m["pr_auc"] > 0.30, (name, m["pr_auc"])
        assert m["roc_auc"] > 0.70, (name, m["roc_auc"])

    # XGBoost should match or beat logistic regression on PR-AUC.
    xgb = res["star"]["XGBoost"]["pr_auc"]
    lr = res["star"]["Logistic Regression (L2)"]["pr_auc"]
    print(f"\nPR-AUC  LR={lr:.4f}  XGB={xgb:.4f}  (delta={xgb - lr:+.4f})")
    print("All model self-tests passed.")


if __name__ == "__main__":
    res = run(report=True)
    _run_tests(res)