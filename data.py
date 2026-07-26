"""
data.py: Shared data loading, cleaning, split, and cross-validation setup.

Uses the UCI Default of Credit Card Clients dataset. 
All models import the same split and folds from this module so comparisons use identical data partitions.
"""

import os
import tempfile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

# Shared schema
DATA_URL = "https://raw.githubusercontent.com/MatteoM95/Default-of-Credit-Card-Clients-Dataset-Analisys/main/dataset/default_of_credit_card_clients.csv"

ID_COL = "ID"
TARGET_COL = "default payment next month"

# Nominal categorical features
CATEGORICAL_COLS = ["SEX", "EDUCATION", "MARRIAGE"]

# Numeric and ordinal features
NUMERIC_COLS = (
    ["LIMIT_BAL", "AGE"]
    + ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)

# Shared experiment settings
RANDOM_STATE = 0
TEST_SIZE = 0.20
N_SPLITS = 10


def load_credit_data(source=DATA_URL, report=True):
    """Load and clean the dataset, returning X, y, and the cleaned frame.

    EDUCATION values 0, 5, and 6 are mapped to 4. 
    MARRIAGE value 0 is mapped to 3. 
    PAY_* values are left unchanged.
    """
    # Fall back to the remot dataset when a local path is missing.
    if (
        isinstance(source, str)
        and not source.startswith(("http://", "https://"))
        and not os.path.exists(source)
    ):
        source = DATA_URL

    raw = pd.read_csv(source)

    # Validate the expected schema.
    missing = {ID_COL, TARGET_COL}.union(CATEGORICAL_COLS, NUMERIC_COLS) - set(raw.columns)
    if missing:
        raise ValueError(f"Input CSV is missing expected columns: {sorted(missing)}")

    df = raw.drop(columns=[ID_COL]).copy()

    # Recode undocumented category values.
    edu_junk = df["EDUCATION"].isin([0, 5, 6]).sum()
    mar_junk = df["MARRIAGE"].isin([0]).sum()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    X = df[CATEGORICAL_COLS + NUMERIC_COLS].copy()
    y = df[TARGET_COL].astype(int).copy()

    if report:
        _diagnostic_report(df, X, y, edu_junk, mar_junk)

    return X, y, df

# a leaked column (a copy of, or deterministic function of, the outcome) would
# correlate near |1.0|. Anything at or above this is flagged for inspection.
LEAKAGE_CORR_THRESHOLD = 0.85

def feature_target_correlations(X, y):
    """Point-biserial (Pearson) correlation of each numeric feature with the
    binary target, ranked by absolute value. Returns a list of (col, corr)."""
    yf = y.astype(float).to_numpy()
    out = []
    for c in NUMERIC_COLS:
        xc = X[c].astype(float).to_numpy()
        out.append((c, 0.0 if np.std(xc) == 0 else float(np.corrcoef(xc, yf)[0, 1])))
    return sorted(out, key=lambda kv: -abs(kv[1]))


def _leakage_report(X, y):
    """Prnt feature-target correlations and leakage verdict."""
    ranked = feature_target_correlations(X, y)
    worst_col, worst = ranked[0]
    print("Leakage check (|correlation| of each numeric feature with the target):")
    for c, v in ranked:
        flag = "   <-- INSPECT" if abs(v) >= LEAKAGE_CORR_THRESHOLD else ""
        print(f"   {c:<11} {v:+.3f}{flag}")
    verdict = "PASS" if abs(worst) < LEAKAGE_CORR_THRESHOLD else "FAIL"
    print(f"   -> {verdict}: max |corr| = {abs(worst):.3f} on {worst_col} "
          f"(threshold {LEAKAGE_CORR_THRESHOLD}); a leaked column would be ~1.0.")
    print()


def _diagnostic_report(df, X, y, edu_junk, mar_junk):
    """Print dataset shape, class balance, cleaning, and feature summaries."""
    line = "=" * 72
    print(line)
    print("DATA DIAGNOSTIC: UCI Default of Credit Card Clients")
    print(line)
    print(f"Rows: {len(df):,}   Features: {X.shape[1]}   (categorical: {len(CATEGORICAL_COLS)}, numeric: {len(NUMERIC_COLS)})")
    print(f"Missing values (post-clean): {int(df.isna().sum().sum())}")
    print()

    pos, n = int(y.sum()), len(y)
    print("Class blance (target = default next month):")
    print(f"   default = 1 : {pos:>6,}  ({pos / n:6.2%})")
    print(f"   default = 0 : {n - pos:>6,}  ({1 - pos / n:6.2%})")
    print("   -> imbalanced; PR-AUC is the primary metric, accuracy is not.")
    print()

    print("Cleaning applied:")
    print(f"   EDUCATION {{0,5,6}} -> 4 (others): {edu_junk} rows recoded")
    print(f"   MARRIAGE  {{0}}     -> 3 (others): {mar_junk} rows recoded")
    print()

    print("Feature dtypes:")
    for col in CATEGORICAL_COLS:
        vals = sorted(X[col].unique().tolist())
        print(f"   {col:<12} categorical  levels={vals}")
    print(f"   {'(numeric)':<12} {len(NUMERIC_COLS)} columns, standardized for dense models / passthrough for trees")
    print()

    # Show numeric features as rows.
    print("Numeric summary (describe, transposed):")
    with pd.option_context("display.width", 120, "display.max_columns", 8):
        print(X[NUMERIC_COLS].describe().T.round(1).to_string())
    print()

    _leakage_report(X, y)
    print(line)


def make_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Create the shared stratified train/test split and return row indices."""
    idx = np.arange(len(X))
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X,
        y,
        idx,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_tr, X_te, y_tr, y_te, idx_tr, idx_te


def make_cv(n_splits=N_SPLITS, random_state=RANDOM_STATE):
    """Create the shared stratified cross-validation splitter."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def _test_cleaning_on_synthetic():
    """Test category recoding on a small synthetic dataset."""
    synth = pd.DataFrame({
        ID_COL: [1, 2, 3, 4, 5],
        "SEX": [1, 2, 1, 2, 1],
        "EDUCATION": [0, 5, 6, 2, 1], # First three become 4
        "MARRIAGE": [0, 1, 2, 3, 1], # First value becomes 3
        "AGE": [24, 30, 45, 51, 33],
        "LIMIT_BAL": [20000, 50000, 90000, 120000, 30000],
        **{c: [0, 0, 0, 0, 0] for c in NUMERIC_COLS if c not in ("AGE", "LIMIT_BAL")},
        TARGET_COL: [0, 1, 0, 1, 0],
    })
    path = os.path.join(tempfile.gettempdir(), "_synthetic_probe.csv")
    synth.to_csv(path, index=False)
    Xs, ys, _ = load_credit_data(source=path, report=False)
    assert Xs["EDUCATION"].tolist() == [4, 4, 4, 2, 1], Xs["EDUCATION"].tolist()
    assert Xs["MARRIAGE"].tolist() == [3, 1, 2, 3, 1], Xs["MARRIAGE"].tolist()
    assert Xs["SEX"].tolist() == [1, 2, 1, 2, 1], "non-junk categorical altered"
    assert ys.tolist() == [0, 1, 0, 1, 0], "target corrupted during clean"


def _run_tests():
    print("\nRunning self-tests...")
    _test_cleaning_on_synthetic()
    X, y, df = load_credit_data(report=False)

    # Shape and integrity
    assert X.shape == (30000, len(CATEGORICAL_COLS) + len(NUMERIC_COLS)), X.shape
    assert df.isna().sum().sum() == 0, "unexpected missing values after clean"
    assert set(y.unique()) == {0, 1}, "target must be binary 0/1"

    # Category cleaning
    assert set(X["EDUCATION"].unique()) <= {1, 2, 3, 4}, X["EDUCATION"].unique()
    assert set(X["MARRIAGE"].unique()) <= {1, 2, 3}, X["MARRIAGE"].unique()

    # Leakage checks
    assert TARGET_COL not in X.columns
    for c in X.columns:
        assert not X[c].equals(y), f"feature {c} is identical to the target"

    # Programmatic leakage check: no numeric feature is (near-)perfectly
    # correlated with the target (a leaked column would sit near |1.0|).
    worst_col, worst_corr = feature_target_correlations(X, y)[0]
    assert abs(worst_corr) < LEAKAGE_CORR_THRESHOLD, \
        f"possible leakage: {worst_col} corr={worst_corr:.3f} >= {LEAKAGE_CORR_THRESHOLD}"

    # Split checks
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = make_split(X, y)
    assert len(idx_tr) + len(idx_te) == len(X)
    assert set(idx_tr).isdisjoint(set(idx_te)), "train/test indices overlap"
    base = y.mean()
    assert (
        abs(y_tr.mean() - base) < 0.01 and abs(y_te.mean() - base) < 0.01
    ), "stratified split did not preserve the default rate"

    # Reproducibility
    _, _, _, _, idx_tr2, _ = make_split(X, y)
    assert np.array_equal(idx_tr, idx_tr2), "split is not reproducible"

    # Cross-validation folds
    cv = make_cv()
    assert cv.get_n_splits() == N_SPLITS
    seen = np.zeros(len(X_tr), dtype=int)
    for _, val in cv.split(X_tr, y_tr):
        seen[val] += 1
    assert np.all(seen == 1), "CV folds must partition the training set exactly"

    print("All self-tests passed.")


if __name__ == "__main__":
    X, y, df = load_credit_data(report=True)
    _run_tests()