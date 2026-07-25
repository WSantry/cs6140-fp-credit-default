"""demo.py: Score individual clients with all three models."""
import numpy as np, xgboost as xgb
import data
from preprocess import feature_names
from models import build_logreg, build_xgboost, pos_weight
from mlp import build_mlp
import evaluate as ev

X, y, _ = data.load_credit_data(report=False)
X_tr, X_te, y_tr, y_te, _, idx_te = data.make_split(X, y)
spw = pos_weight(y_tr)

print("Training the three tuned models...")
lr = build_logreg(C=0.03).fit(X_tr, y_tr)
xgbp = build_xgboost(
    scale_pos_weight=spw,
    max_depth=4,
    n_estimators=300,
    learning_rate=0.03,
).fit(X_tr, y_tr)
mlp = build_mlp(
    pos_weight=spw,
    hidden_layers=(256, 128),
    dropout=0.4,
    lr=1e-3,
).fit(X_tr, y_tr)

# Cost optimal threshold for each model
p_lr, p_xgb, p_mlp = (
    m.predict_proba(X_te)[:, 1]
    for m in (lr, xgbp, mlp)
)
t = {
    n: ev.cost_threshold_sweep(y_te, p)[1]
    for n, p in [
        ("LR", p_lr),
        ("XGB", p_xgb),
        ("MLP", p_mlp),
    ]
}

# XGBoost SHAP values 
pre = xgbp.named_steps["pre"]
names = [
    n.replace("num__", "").replace("cat__", "")
    for n in feature_names(pre)
]
booster = xgbp.named_steps["clf"].get_booster()
Z_te = pre.transform(X_te)
shap = booster.predict(
    xgb.DMatrix(
        Z_te,
        feature_names=list(feature_names(pre)),
    ),
    pred_contribs=True,
)[:, :-1]


def show(i):
    truth = "DEFAULTED" if y_te.iloc[i] == 1 else "repaid"
    print(
        f"\n{'=' * 58}\n"
        f"Client (test row {int(idx_te[i])}) — actually {truth}"
    )
    print(
        f"   PAY_0={X_te.iloc[i]['PAY_0']:+.0f}  "
        f"LIMIT_BAL={X_te.iloc[i]['LIMIT_BAL']:,.0f}  "
        f"BILL_AMT1={X_te.iloc[i]['BILL_AMT1']:,.0f}"
    )
    for n, p, tt in [
        ("Logistic Reg", p_lr[i], t["LR"]),
        ("XGBoost", p_xgb[i], t["XGB"]),
        ("MLP", p_mlp[i], t["MLP"]),
    ]:
        flag = "FLAG" if p >= tt else "approve"
        print(
            f"   {n:<13} P(default)={p:0.2f}   "
            f"decision@t*={tt:0.2f}: {flag}"
        )
    top = np.argsort(-np.abs(shap[i]))[:3]
    drivers = ", ".join(
        f"{names[j]} ({shap[i][j]:+.2f})"
        for j in top
    )
    print(f"   XGBoost top drivers (SHAP log-odds): {drivers}")


# Clear default, clear repayment, and borderline case.
defs = np.where(y_te.values == 1)[0]
nons = np.where(y_te.values == 0)[0]
show(defs[np.argmax(p_xgb[defs])])
show(nons[np.argmin(p_xgb[nons])])
border = np.argmin(np.abs(p_xgb - t["XGB"]))
show(border)