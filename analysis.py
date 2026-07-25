"""
analysis.py: Interpretability, error-overlap, and model-comparison figures.

Three things the top-line scores don't tell you, all built on the locked models:
  1. WHICH features drive the winner. 
     XGBoost gain importance + exact TreeSHAP, plus the signed logistic regression coefficients as the interpretable cross-check.
  2. WHERE each model fails and whether they fail TOGETHER. 
     Using the savd test probabilities and each model's cost-optimal threshold  
     we compute the false-negative / false-positive sets and their overlap. 
     If the three models miss the same defaulters, the errors are about the data (irriducible); 
     if they miss different ones, an ensemble could help.
  3. Report-quality comparison figures: overlaid PR curves (primary metric) and
     overlaid reliability curves (calibration), all three models on one axis.
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.calibration import calibration_curve

import data
import evaluate as ev
from preprocess import feature_names
from models import build_logreg, build_xgboost, pos_weight

BLUE, RED, GREEN = "#1F618D", "#C0392B", "#27AE60"


def _clean(name):
    """Remove ColumnTransformer prefixes for display."""
    return name.replace("num__", "").replace("cat__", "")


# Interpretability
def xgb_importance_and_shap(xgb_pipe, X_tr, X_te, top=12):
    pre = xgb_pipe.named_steps["pre"]
    names = [_clean(n) for n in feature_names(pre)]
    booster = xgb_pipe.named_steps["clf"].get_booster()

    # Gain importance
    gain = xgb_pipe.named_steps["clf"].feature_importances_
    gain_s = pd.Series(gain, index=names).sort_values(ascending=False)

    # Exact TreeSHAP, the last column is bias.
    Z_te = pre.transform(X_te)
    contribs = booster.predict(xgb.DMatrix(Z_te, feature_names=list(feature_names(pre))), pred_contribs=True)
    shap = contribs[:, :-1]
    mean_abs = pd.Series(np.abs(shap).mean(0), index=names).sort_values(ascending=False)

    # Gain chart
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    gain_s.head(top)[::-1].plot.barh(ax=ax, color=BLUE)
    ax.set_xlabel("gain importance"); ax.set_title("XGBoost feature importance (gain)")
    fig.tight_layout(); fig.savefig("fig_xgb_gain.png", dpi=120); plt.close(fig)

    # SHAP beeswarm
    order = mean_abs.head(top).index.tolist()
    idx_map = {n: i for i, n in enumerate(names)}
    fig, ax = plt.subplots(figsize=(7, 5))
    rng = np.random.default_rng(0)
    for row, feat in enumerate(order[::-1]):
        j = idx_map[feat]
        sv = shap[:, j]
        fv = Z_te[:, j].astype(float)
        # Normalize feature values for coloring
        lo, hi = np.percentile(fv, 2), np.percentile(fv, 98)
        c = np.clip((fv - lo) / (hi - lo + 1e-9), 0, 1)
        y = row + rng.uniform(-0.18, 0.18, size=len(sv))
        ax.scatter(sv, y, c=c, cmap="coolwarm", s=6, alpha=0.5, linewidths=0)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(range(len(order)), order[::-1])
    ax.set_xlabel("SHAP value (impact on log-odds of default)")
    ax.set_title("XGBoost TreeSHAP — top features (red = high feature value)")
    fig.tight_layout(); fig.savefig("fig_xgb_shap.png", dpi=120); plt.close(fig)

    return gain_s, mean_abs


def lr_coefficients(lr_pipe, top=12):
    pre = lr_pipe.named_steps["pre"]
    names = [_clean(n) for n in feature_names(pre)]
    coef = lr_pipe.named_steps["clf"].coef_.ravel()
    s = pd.Series(coef, index=names)
    top_s = s.reindex(s.abs().sort_values(ascending=False).index).head(top)[::-1]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    colors = [RED if v > 0 else BLUE for v in top_s.values]
    top_s.plot.barh(ax=ax, color=colors)
    ax.set_xlabel("coefficient (log-odds; + pushes toward default)")
    ax.set_title("Logistic regression coefficients (signed)")
    fig.tight_layout(); fig.savefig("fig_lr_coef.png", dpi=120); plt.close(fig)
    return s


# Error overlap
def error_overlap(res):
    y = np.asarray(res["y_test"]).astype(int)
    probs, tstars = res["probs"], res["tstars"]
    names = list(probs.keys())

    preds = {n: (probs[n] >= tstars[n]).astype(int) for n in names}
    fn_sets = {n: set(np.where((preds[n] == 0) & (y == 1))[0]) for n in names}  # Missed defaults.
    fp_sets = {n: set(np.where((preds[n] == 1) & (y == 0))[0]) for n in names}

    def jac(a, b):
        return len(a & b) / len(a | b) if (a | b) else 0.0

    print("\n=== Missed defaults (false negatives) at each model's t* ===")
    for n in names:
        print(f"   {n:<20} FN = {len(fn_sets[n]):>4}")
    print("\nPairwise Jaccard overlap of the MISSED-DEFAULT sets:")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            print(f"   {a:<20} vs {b:<20} Jaccard={jac(fn_sets[a], fn_sets[b]):.3f}"
                  f"   shared={len(fn_sets[a] & fn_sets[b])}")

    all_fn = set(np.where(y == 1)[0])
    missed_by_all = set.intersection(*fn_sets.values())
    missed_by_none = all_fn - set.union(*fn_sets.values())
    print(f"\nOf {len(all_fn)} true defaulters in the test set:")
    print(f"   missed by ALL three models : {len(missed_by_all)} "
          f"({len(missed_by_all)/len(all_fn):.1%})  <- irreducible-looking")
    print(f"   caught by ALL three models : {len(missed_by_none)} "
          f"({len(missed_by_none)/len(all_fn):.1%})")

    caught_by_xgb_missed_by_others = (
            (all_fn - fn_sets["XGBoost"])
            & (fn_sets["Logistic Regression"] | fn_sets["MLP"])
    )
    print(f"   caught by XGBoost, missed by >=1 other : {len(caught_by_xgb_missed_by_others)}")

    caught_by_others_missed_by_xgb = (
            fn_sets["XGBoost"]
            & ((all_fn - fn_sets["Logistic Regression"])
               | (all_fn - fn_sets["MLP"]))
    )
    print(f"   missed by XGBoost, caught by >=1 other : {len(caught_by_others_missed_by_xgb)}")

    print(f"   disagreed on (some miss)   : "
          f"{len(all_fn) - len(missed_by_all) - len(missed_by_none)}")
    return {"fn_sets": fn_sets, "missed_by_all": missed_by_all}


# Lift analysis
def lift_analysis(res, plot_path="fig_lift.png"):
    """Compute lift metrics and review-depth summary for each model"""
    y = np.asarray(res["y_test"]).astype(int)
    probs = res["probs"]
    base_rate = float(y.mean())
    n_total = len(y)
    colors = {"Logistic Regression": BLUE, "XGBoost": RED, "MLP": GREEN}

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.plot([0, 1], [0, 1], "k:", lw=1, label="random baseline")
    ax.plot([0, base_rate, 1], [0, 1, 1], "k--", lw=0.9, label="perfect model")
    for name, p in probs.items():
        x, gain, _ = ev.lift_curve(y, p)
        ax.plot(x, gain, color=colors.get(name), label=name)
    ax.set_xlabel("Fraction of records reviewed")
    ax.set_ylabel("Fraction of defaulters captured")
    ax.set_title("Cumulative Gains Chart")
    ax.legend(fontsize=8)
    fig.savefig(plot_path, dpi=120);
    plt.close(fig)

    # Area ratios
    print("\n=== Area Ratios (normalized Gini; 1 = perfect, 0 = random) ===")
    ars = {}
    for name, p in probs.items():
        ar = ev.area_ratio(y, p)
        ars[name] = ar
        print(f"  {name:<22} AR = {ar:.4f}")

    # Lift at fixed review depths
    depths = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
    print("\n=== Lift at key review depths ===")
    header = f"  {'Depth':>8}" + "".join(f"  {n:>22}" for n in probs)
    print(header)
    for d in depths:
        row = f"  {d:>8.0%}"
        for name, p in probs.items():
            x, gain, _ = ev.lift_curve(y, p)
            # Use the first step at or after the target depth.
            idx = int(np.searchsorted(x, d, side="left"))
            idx = min(idx, len(x) - 1)
            lift_at = gain[idx] / x[idx]
            n_reviewed = int(round(x[idx] * n_total))
            row += f"  {lift_at:>8.3f}x  ({n_reviewed:>5,} records)"
        print(row)

    # Records needed to reach each recall target
    targets = [0.50, 0.60, 0.70, 0.80, 0.90]
    print("\n=== Records to review to capture X% of defaulters ===")
    header = f"  {'Target':>8}" + "".join(f"  {n:>22}" for n in probs) + f"  {'Random':>16}"
    print(header)
    for target in targets:
        row = f"  {target:>8.0%}"
        for name, p in probs.items():
            x, gain, _ = ev.lift_curve(y, p)
            idx = int(np.searchsorted(gain, target, side="left"))
            idx = min(idx, len(x) - 1)
            n_needed = int(np.ceil(x[idx] * n_total))
            row += f"  {n_needed:>8,} ({x[idx]:>5.1%} of data)"
        random_needed = int(np.ceil(target * n_total))
        row += f"  {random_needed:>8,} ({target:>5.1%} of data)"
        print(row)

    return ars


# Comparison figures
def comparison_curves(res):
    y = np.asarray(res["y_test"]).astype(int)
    probs = res["probs"]
    colors = {"Logistic Regression": BLUE, "XGBoost": RED, "MLP": GREEN}
    base = y.mean()

    # Precision-recall curves
    fig, ax = plt.subplots(figsize=(6, 5))
    for n, p in probs.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=colors.get(n), label=f"{n} (AP={average_precision_score(y, p):.3f})")
    ax.axhline(base, ls=":", color="k", label=f"no-skill ({base:.3f})")
    ax.set_xlabel("recall"); ax.set_ylabel("precision")
    ax.set_title("Precision–Recall (primary metric)"); ax.legend()
    fig.tight_layout(); fig.savefig("fig_pr_curves.png", dpi=120); plt.close(fig)

    # Reliability curves
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k:", label="perfect")
    for n, p in probs.items():
        fp, mp = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mp, fp, "o-", color=colors.get(n), label=n)
    ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed default rate")
    ax.set_title("Reliability (calibration)"); ax.legend()
    fig.tight_layout(); fig.savefig("fig_reliability_all.png", dpi=120); plt.close(fig)


def main():
    X, y, _ = data.load_credit_data(report=False)
    X_tr, X_te, y_tr, y_te, _, _ = data.make_split(X, y)
    spw = pos_weight(y_tr)

    # Refit tuned models for interpretation
    lr = build_logreg(C=0.03).fit(X_tr, y_tr)
    xgb_pipe = build_xgboost(scale_pos_weight=spw, max_depth=4, n_estimators=300,  learning_rate=0.03).fit(X_tr, y_tr)

    gain_s, shap_s = xgb_importance_and_shap(xgb_pipe, X_tr, X_te)
    coef_s = lr_coefficients(lr)

    print("=== XGBoost top features ===")
    print("by gain :", ", ".join(gain_s.head(5).index))
    print("by |SHAP|:", ", ".join(shap_s.head(5).index))
    print("\n=== Logistic regression: strongest default-increasing features ===")
    print(", ".join(coef_s.sort_values(ascending=False).head(5).index))

    with open("final_results.pkl", "rb") as f:
        res = pickle.load(f)
    error_overlap(res)
    ars = lift_analysis(res)
    # Add area ratios to both metric tables
    for name, ar in ars.items():
        res["metrics_star"][name]["area_ratio"] = ar
        res["metrics_half"][name]["area_ratio"] = ar
    print("\n=== FINAL COMPARISON with Area Ratio @ cost-optimal threshold ===")
    print(ev.summarize_models(res["metrics_star"]).round(4).to_string())
    print("\n@ default 0.5 threshold:")
    print(ev.summarize_models(res["metrics_half"]).round(4).to_string())
    comparison_curves(res)


if __name__ == "__main__":
    main()