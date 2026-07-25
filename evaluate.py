"""evaluate.py: Shared evaluation metrics, plots, threshold selection, and error analysis."""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Use a non-interactive backend for saved plots.
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss,
    roc_curve, precision_recall_curve,
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import cross_val_score

# False negatives are weighted 5x more than false positives.
# Treat these costs as assumptions and test alternatives with cost_ratio_sensitivity().
COST_FP = 1.0 # False positive cost.
COST_FN = 5.0 # False negative cost.

POS_LABEL = 1 # Default is the postive class.


# Metrics
def standard_metrics(y_true, y_prob, threshold=0.5):
    """Compute classification and probability metric at a threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),   # Primary metric.
        "brier": brier_score_loss(y_true, y_prob),
    }


def print_metrics_report(name, m):
    """Print a formatted metric report."""
    print("=" * 60)
    print(f"MODEL: {name}   (threshold = {m['threshold']:.3f})")
    print("=" * 60)
    print("Confusion matrix:")
    print(f"                 pred 0     pred 1")
    print(f"   actual 0   {m['tn']:>8,}   {m['fp']:>8,}")
    print(f"   actual 1   {m['fn']:>8,}   {m['tp']:>8,}")
    print()
    print(f"   accuracy            {m['accuracy']:.4f}")
    print(f"   precision (default) {m['precision']:.4f}")
    print(f"   recall    (default) {m['recall']:.4f}")
    print(f"   f1        (default) {m['f1']:.4f}")
    print("   " + "-" * 30)
    print(f"   PR-AUC  (primary)   {m['pr_auc']:.4f}")
    print(f"   ROC-AUC             {m['roc_auc']:.4f}")
    print(f"   Brier score         {m['brier']:.4f}   (lower = better calibrated)")
    print("=" * 60)


# Cross validation
def cv_scores(estimator, X, y, cv, scoring=("average_precision", "roc_auc"), plot_path=None):
    """Return per-fold CV scores and summary statistics.

    Optionally save a bar chart for the first scoring metric.
    """
    scoring = list(scoring)
    rows = {}
    for s in scoring:
        fold = cross_val_score(estimator, X, y, cv=cv, scoring=s, n_jobs=-1)
        rows[s] = fold

    df = pd.DataFrame(rows)
    df.index = [f"fold_{i+1}" for i in range(len(df))]
    summary = pd.DataFrame({"mean": df.mean(), "std": df.std()}).T

    if plot_path:
        primary = scoring[0]
        vals = df[primary].values
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(range(1, len(vals) + 1), vals, color="#1F618D", alpha=0.85)
        ax.axhline(vals.mean(), color="#C0392B", ls="--",
                   label=f"mean = {vals.mean():.3f}")
        ax.set_xlabel("fold")
        ax.set_ylabel(primary)
        ax.set_title(f"Per-fold {primary} (mean +/- {vals.std():.3f})")
        ax.set_xticks(range(1, len(vals) + 1))
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_path, dpi=120)
        plt.close(fig)

    return df, summary


# Calibration
def reliability_curve(y_true, y_prob, n_bins=10, plot_path=None, label="model"):
    """Return calibration points and optionally save a reliability plot;"""
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    if plot_path:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot([0, 1], [0, 1], "k:", label="perfectly calibrated")
        ax.plot(mean_pred, frac_pos, "o-", color="#1F618D", label=label)
        ax.set_xlabel("mean predicted probability")
        ax.set_ylabel("observed fraction of defaults")
        ax.set_title("Reliability curve")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_path, dpi=120)
        plt.close(fig)
    return mean_pred, frac_pos


# Cost-based threshold selection
def cost_threshold_sweep(y_true, y_prob, cost_fp=COST_FP, cost_fn=COST_FN, n_thresholds=101, plot_path=None):
    """Return threshold costs, the minimum-cost threshold, and its cost."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    thresholds = np.linspace(0.0, 1.0, n_thresholds)

    rows = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        fp = int(np.sum((y_pred == 1) & (y_true == 0)))
        fn = int(np.sum((y_pred == 0) & (y_true == 1)))
        rows.append({"threshold": t, "fp": fp, "fn": fn,
                     "cost": cost_fp * fp + cost_fn * fn})
    df = pd.DataFrame(rows)

    best = df.loc[df["cost"].idxmin()]
    best_threshold, best_cost = float(best["threshold"]), float(best["cost"])

    if plot_path:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(df["threshold"], df["cost"], color="#1F618D")
        ax.axvline(best_threshold, color="#C0392B", ls="--",
                   label=f"min-cost t = {best_threshold:.2f}")
        ax.set_xlabel("threshold")
        ax.set_ylabel(f"total cost  (FP={cost_fp}, FN={cost_fn})")
        ax.set_title("Cost vs. decision threshold")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_path, dpi=120)
        plt.close(fig)

    return df, best_threshold, best_cost


# Error extraction
def extract_errors(y_true, y_prob, threshold, X_ref, idx_ref):
    """Return false-positive and false-negative rows by original row ID."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    Xr = X_ref.reset_index(drop=True).copy()
    Xr["_orig_idx"] = np.asarray(idx_ref)
    Xr["_y_true"] = y_true
    Xr["_y_prob"] = y_prob

    fp = Xr[(y_pred == 1) & (y_true == 0)].set_index("_orig_idx")
    fn = Xr[(y_pred == 0) & (y_true == 1)].set_index("_orig_idx")
    return fp, fn


def cost_ratio_sensitivity(y_true, y_prob, ratios=(1, 2, 3, 5, 8, 10, 15, 20), cost_fp=1.0, plot_path=None):
    """Evaluate the cost-optimal threshold across FN:FP cost ratios."""
    rows = []
    for r in ratios:
        _, t_star, cost = cost_threshold_sweep(y_true, y_prob,
                                               cost_fp=cost_fp, cost_fn=float(r))
        m = standard_metrics(y_true, y_prob, threshold=t_star)
        rows.append({"ratio_fn_fp": r, "t_star": round(t_star, 3),
                     "recall": round(m["recall"], 3),
                     "precision": round(m["precision"], 3),
                     "fp": m["fp"], "fn": m["fn"], "total_cost": round(cost, 1)})
    df = pd.DataFrame(rows)

    if plot_path:
        fig, ax1 = plt.subplots(figsize=(6.5, 4))
        ax1.plot(df["ratio_fn_fp"], df["t_star"], "o-", color="#1F618D")
        ax1.set_xlabel("cost ratio  FN : FP")
        ax1.set_ylabel("cost-optimal threshold  t*", color="#1F618D")
        ax1.tick_params(axis="y", labelcolor="#1F618D")
        ax2 = ax1.twinx()   # Plot recall and precision on a second axis.
        ax2.plot(df["ratio_fn_fp"], df["recall"], "s--", color="#C0392B",
                 label="recall")
        ax2.plot(df["ratio_fn_fp"], df["precision"], "^--", color="#27AE60",
                 label="precision")
        ax2.set_ylabel("recall / precision at t*")
        ax2.legend(loc="center right")
        ax1.set_title("Operating point vs. cost ratio (degenerates past ~8:1)")
        fig.tight_layout()
        fig.savefig(plot_path, dpi=120)
        plt.close(fig)

    return df


def lift_curve(y_true, y_prob):
    """Return population fraction, cumulative gain, and lift by score rank."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        raise ValueError("lift_curve requires at least one positive example")

    order = np.argsort(y_prob)[::-1]
    y_sorted = y_true[order]

    x = np.concatenate([[0.0], np.arange(1, n + 1) / n])
    gain = np.concatenate([[0.0], np.cumsum(y_sorted) / n_pos])
    # Define lift as 1.0 at the origin.
    with np.errstate(invalid="ignore"):
        lift_vals = np.where(x == 0, 1.0, gain / x)
    return x, gain, lift_vals


def area_ratio(y_true, y_prob):
    """Return the normalized gains-curve area above the random baseline."""
    x, gain, _ = lift_curve(y_true, y_prob)
    base_rate = float(np.asarray(y_true).mean())

    # Support both NumPy 1.x and 2.x.
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    model_area = float(_trapz(gain, x))
    perfect_area = 1.0 - base_rate / 2.0   # Perfect gains-curve area.
    random_area = 0.5

    return (model_area - random_area) / (perfect_area - random_area)


def summarize_models(named_metrics):
    """Return a comparison table for model metric dictionaries."""
    cols = ["pr_auc", "roc_auc", "area_ratio", "brier", "precision", "recall",
            "f1", "accuracy", "threshold"]
    table = pd.DataFrame(named_metrics).T
    cols = [c for c in cols if c in table.columns]
    return table[cols].sort_values("pr_auc", ascending=False)


# Self-test
def _run_tests():
    import data
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.linear_model import LogisticRegression

    print("\nEvaluate harness self-test (quick class-weighted LR on real split)...")
    X, y, _ = data.load_credit_data(report=False)
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = data.make_split(X, y)

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), data.CATEGORICAL_COLS),
        ("num", StandardScaler(), data.NUMERIC_COLS),
    ])
    clf = Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=2000, class_weight="balanced"))])
    clf.fit(X_tr, y_tr)
    prob = clf.predict_proba(X_te)[:, 1]

    m = standard_metrics(y_te, prob, threshold=0.5)
    print_metrics_report("Logistic Regression (baseline)", m)

    # Check the expected baseline range
    assert 0.40 <= m["pr_auc"] <= 0.60, m["pr_auc"]
    assert 0.70 <= m["roc_auc"] <= 0.82, m["roc_auc"]
    assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == len(y_te)

    # Run cross-validation on the shard folds.
    df_cv, summ = cv_scores(clf, X_tr, y_tr, data.make_cv(),
                            plot_path="fig_cv_folds.png")
    print("\nCV per-fold scores:\n", df_cv.round(4))
    print("\nCV summary:\n", summ.round(4))
    assert df_cv.shape[0] == data.N_SPLITS

    # The minimum sweep cost cannot exceed the cost at threshold 0.5.
    sweep, t_star, cost_star = cost_threshold_sweep(y_te, prob, plot_path="fig_cost.png")
    cost_at_half = float(sweep.iloc[(sweep["threshold"] - 0.5).abs().idxmin()]["cost"])
    print(f"\nCost-optimal threshold = {t_star:.3f}  (total cost = {cost_star:,.0f}; "
          f"cost at 0.5 = {cost_at_half:,.0f})")
    assert cost_star <= cost_at_half + 1e-9, "sweep should never do worse than 0.5"

    # Check calibration and error extraction.
    reliability_curve(y_te, prob, plot_path="fig_reliability.png", label="LR baseline")
    fp, fn = extract_errors(y_te, prob, t_star, X_te, idx_te)
    print(f"At t*={t_star:.3f}:  false positives = {len(fp):,}, "
          f"false negatives = {len(fn):,}")

    # Check cost-ratio sensitivity.
    sens = cost_ratio_sensitivity(y_te, prob, plot_path="fig_cost_ratio.png")
    print("\nCost-ratio sensitivity (t* and confusion at t*):")
    print(sens.to_string(index=False))
    # The optimal threshold should not increase with FN cost.
    assert (sens["t_star"].diff().dropna() <= 1e-9).all(), "t* should not rise with FN cost"

    print("\nAll evaluate self-tests passed.")


if __name__ == "__main__":
    _run_tests()