"""10-fold CV diagnostic for the already-selected best configs (test metrics are
fold-count-independent, so only the CV column needs refreshing)."""
import numpy as np
import data, evaluate as ev
from models import build_logreg, build_xgboost, pos_weight
from mlp import build_mlp
from sklearn.model_selection import cross_val_score

X, y, _ = data.load_credit_data(source="default_of_credit_card_clients.csv", report=False)
X_tr, X_te, y_tr, y_te, _, _ = data.make_split(X, y)
cv = data.make_cv()  # N_SPLITS=10 now
spw = pos_weight(y_tr)

best = {
    "Logistic Regression": build_logreg(C=0.03),
    "XGBoost": build_xgboost(scale_pos_weight=spw, max_depth=4, n_estimators=300, learning_rate=0.03),
    "MLP": build_mlp(pos_weight=spw, hidden_layers=(128,64), dropout=0.2, lr=1e-3),
}
print(f"{'model':<22}{'CV PR-AUC (10-fold)':<26}{'CV ROC-AUC (10-fold)'}")
for name, pipe in best.items():
    ap = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="average_precision", n_jobs=1)
    roc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=1)
    print(f"{name:<22}{ap.mean():.4f} +/- {ap.std():.4f}      {roc.mean():.4f} +/- {roc.std():.4f}")
