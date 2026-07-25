"""tune.py: Hyperparameter tuning on shared CV folds with held-out test evaluation."""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from scipy.stats import loguniform, randint, uniform

import data
import evaluate as ev
from models import build_logreg, build_xgboost, pos_weight

SCORING = "average_precision"  # PR-AUC
N_ITER = 20  # Random configurations per model.


def _grid_search(pipe, grid, X_tr, y_tr, cv):
    gs = GridSearchCV(
        pipe,
        grid,
        scoring=SCORING,
        cv=cv,
        n_jobs=1,
        refit=True,
        return_train_score=False,
    )
    gs.fit(X_tr, y_tr)
    return gs


def tune_logreg(X_tr, y_tr, cv):
    """Tune C for L2 logistic regression."""
    grid = {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}
    return _grid_search(build_logreg(), grid, X_tr, y_tr, cv)


def tune_xgboost(X_tr, y_tr, cv, spw):
    """Tune XGBoost depth, size, and learning rate."""
    grid = {
        "clf__max_depth": [3, 4, 6],
        "clf__n_estimators": [300, 600],
        "clf__learning_rate": [0.03, 0.1],
    }
    pipe = build_xgboost(scale_pos_weight=spw, n_jobs=1)
    return _grid_search(pipe, grid, X_tr, y_tr, cv)


def ranked_results(gs, top=None):
    """Return ranked CV scores and parameters."""
    r = pd.DataFrame(gs.cv_results_)
    keep = [c for c in r.columns if c.startswith("param_")]
    out = (
        r[keep + ["mean_test_score", "std_test_score", "rank_test_score"]]
        .sort_values("rank_test_score")
        .rename(columns=lambda c: c.replace("param_clf__", ""))
    )
    return out.head(top) if top else out


def xgb_heatmap(gs, plot_path):
    """Plot mean CV PR-AUC by depth and estimator count."""
    r = pd.DataFrame(gs.cv_results_)
    piv = r.pivot_table(
        index="param_clf__max_depth",
        columns="param_clf__n_estimators",
        values="mean_test_score",
        aggfunc="mean",
    )
    fig, ax = plt.subplots(figsize=(5.5, 4))
    im = ax.imshow(piv.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(piv.columns)), piv.columns)
    ax.set_yticks(range(len(piv.index)), piv.index)
    ax.set_xlabel("n_estimators")
    ax.set_ylabel("max_depth")
    ax.set_title("XGBoost CV PR-AUC (avg over learning_rate)")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(
                j,
                i,
                f"{piv.values[i, j]:.3f}",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, label="mean CV PR-AUC")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)


def run_tuning(report=True):
    X, y, _ = data.load_credit_data(report=False)
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = data.make_split(X, y)
    cv = data.make_cv()
    spw = pos_weight(y_tr)

    gs_lr = tune_logreg(X_tr, y_tr, cv)
    gs_xgb = tune_xgboost(X_tr, y_tr, cv, spw)
    xgb_heatmap(gs_xgb, "fig_xgb_grid.png")

    tuned = {
        "Logistic Regression (L2, tuned)": gs_lr.best_estimator_,
        "XGBoost (tuned)": gs_xgb.best_estimator_,
    }

    metrics_star = {}
    for name, est in tuned.items():
        p = est.predict_proba(X_te)[:, 1]
        _, t_star, _ = ev.cost_threshold_sweep(y_te, p)
        metrics_star[name] = ev.standard_metrics(y_te, p, threshold=t_star)
        ev.reliability_curve(
            y_te,
            p,
            label=name,
            plot_path=f"fig_reliability_{name.split()[0].lower()}_tuned.png",
        )

    if report:
        print("\n=== Logistic Regression — CV grid (ranked by PR-AUC) ===")
        print(ranked_results(gs_lr).to_string(index=False))
        print(
            f"best C = {gs_lr.best_params_['clf__C']}   "
            f"CV PR-AUC = {gs_lr.best_score_:.4f}"
        )

        print("\n=== XGBoost — CV grid (top 6 by PR-AUC) ===")
        print(ranked_results(gs_xgb, top=6).to_string(index=False))
        print(f"best params = {gs_xgb.best_params_}")
        print(f"CV PR-AUC = {gs_xgb.best_score_:.4f}")

        print("\n" + "=" * 64)
        print("TUNED COMPARISON @ cost-optimal threshold (sortd by PR-AUC)")
        print("=" * 64)
        print(ev.summarize_models(metrics_star).round(4).to_string())

    return {"gs_lr": gs_lr, "gs_xgb": gs_xgb, "metrics_star": metrics_star}


# Random search
def _random_search(
    pipe,
    distributions,
    X_tr,
    y_tr,
    cv,
    n_iter=N_ITER,
    random_state=0,
):
    """Run randomized search on the shared folds."""
    rs = RandomizedSearchCV(
        pipe,
        distributions,
        n_iter=n_iter,
        scoring=SCORING,
        cv=cv,
        n_jobs=1,
        refit=True,
        return_train_score=False,
        random_state=random_state,
    )
    rs.fit(X_tr, y_tr)
    return rs


def tune_logreg_random(X_tr, y_tr, cv, n_iter=N_ITER):
    """Search C log-uniformly from 0.001 to 100."""
    distributions = {"clf__C": loguniform(1e-3, 100)}
    return _random_search(build_logreg(), distributions, X_tr, y_tr, cv, n_iter)


def tune_xgboost_random(X_tr, y_tr, cv, spw, n_iter=N_ITER):
    """Search a wider XGBoost parameter space."""
    distributions = {
        "clf__max_depth": randint(2, 9),
        "clf__n_estimators": randint(100, 701),
        "clf__learning_rate": loguniform(5e-3, 0.3),
        "clf__subsample": uniform(0.5, 0.5),
        "clf__colsample_bytree": uniform(0.5, 0.5),
    }
    pipe = build_xgboost(scale_pos_weight=spw, n_jobs=1)
    return _random_search(pipe, distributions, X_tr, y_tr, cv, n_iter)


def tune_mlp_random(X_tr, y_tr, cv, spw, n_iter=N_ITER):
    """Search MLP architecture, dropout, and learning rate."""
    from mlp import build_mlp

    distributions = {
        "clf__hidden_layers": [
            (64,),
            (128,),
            (64, 32),
            (128, 64),
            (256, 128),
            (128, 64, 32),
        ],
        "clf__dropout": uniform(0.1, 0.4),
        "clf__lr": loguniform(3e-4, 1e-2),
    }
    return _random_search(
        build_mlp(pos_weight=spw),
        distributions,
        X_tr,
        y_tr,
        cv,
        n_iter,
    )


if __name__ == "__main__":
    res = run_tuning(report=True)
    assert res["gs_xgb"].best_score_ >= 0.55, res["gs_xgb"].best_score_
    print("\nTuning run complete.")