"""preprocess.py: Preprocessing for dense and tree models using the same feature columns.

Dense models standardize numeric features; tree models pass them through.
Both variants one-hot the same categorical features and ignore unknown values.
Column definitions come from data.py.
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from data import CATEGORICAL_COLS, NUMERIC_COLS


def _one_hot():
    # Use dense output for downstream models.
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def make_dense_preprocessor():
    """One-hot categoricals and standardize numerics."""
    return ColumnTransformer(
        transformers=[
            ("cat", _one_hot(), CATEGORICAL_COLS),
            ("num", StandardScaler(), NUMERIC_COLS),
        ],
        remainder="drop",
    )


def make_tree_preprocessor():
    """One-hot categoricals and pass numerics through unchanged."""
    return ColumnTransformer(
        transformers=[
            ("cat", _one_hot(), CATEGORICAL_COLS),
            ("num", "passthrough", NUMERIC_COLS),
        ],
        remainder="drop",
    )


def feature_names(preprocessor):
    """Return output column names from a fitted preprocessor."""
    return list(preprocessor.get_feature_names_out())


# Self-tests

def _run_tests():
    import numpy as np
    import data

    print("\nPreprocess self-tests...")
    X, y, _ = data.load_credit_data(report=False)
    X_tr, X_te, y_tr, y_te, _, _ = data.make_split(X, y)

    dense = make_dense_preprocessor().fit(X_tr)
    tree = make_tree_preprocessor().fit(X_tr)

    Zd_tr, Zt_tr = dense.transform(X_tr), tree.transform(X_tr)
    Zd_te = dense.transform(X_te)

    # Both variants exposes the same feature columns.
    assert feature_names(dense) == feature_names(tree), \
        "dense and tree variants must expose the same columns"
    # Train and test transforms have the same width.
    assert Zd_tr.shape[1] == Zd_te.shape[1] == Zt_tr.shape[1]

    # Dense numerics are standardized, tree numerics remain raw.
    names = feature_names(dense)
    j = names.index("num__LIMIT_BAL")
    assert abs(Zd_tr[:, j].mean()) < 1e-6 and abs(Zd_tr[:, j].std() - 1) < 1e-2, \
        "dense numeric column should be standardized"
    assert Zt_tr[:, j].std() > 100, "tree numeric column should be raw (unscaled)"

    # One-hot categorical columns match exactly
    cat_idx = [i for i, n in enumerate(names) if n.startswith("cat__")]
    assert np.array_equal(Zd_tr[:, cat_idx], Zt_tr[:, cat_idx]), \
        "one-hot categorical block must match across variants"

    # Unknown categories encode as all zeros.
    X_novel = X_te.iloc[:3].copy()
    X_novel["EDUCATION"] = 99   # a level never seen in training
    Z_novel = dense.transform(X_novel)  # must not raise
    edu_cols = [i for i, n in enumerate(names) if n.startswith("cat__EDUCATION")]
    assert np.all(Z_novel[:, edu_cols] == 0), \
        "unknown category should encode as all-zeros"

    print(f"  feature columns: {len(names)}  (categorical one-hot + numeric)")
    print("All preprocess self-tests passed.")


if __name__ == "__main__":
    _run_tests()