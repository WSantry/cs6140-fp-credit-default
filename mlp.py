"""
mlp.py — the third model: a small PyTorch MLP with batch normalization and
dropout, wrapped to the sklearn estimator contract.

The proposal specifies dropout + batch normalization, which sklearn's
MLPClassifier does not expose, so we implement the net in PyTorch and wrap it in
a thin sklearn-compatible estimator (fit / predict_proba / get_params /
set_params). That wrapper is what lets the MLP drop into the exact same
Pipeline(dense_preprocessor -> model), GridSearchCV, and evaluate.py harness as
logistic regression and XGBoost — same folds, same metrics, same threshold
logic, so the three-way comparison stays controlled.

Design choices that matter for a FAIR comparison (the proposal's "did the neural
net get a fair shot" concern):
  * Each hidden block is Linear -> BatchNorm1d -> ReLU -> Dropout. BatchNorm
    stabilizes training on the standardized features; dropout is the stochastic
    regularizer.
  * Imbalance handled the same way as the other models: a positive-class weight
    in BCEWithLogitsLoss (the class-weighting analogue), not resampling.
  * Early stopping on an internal stratified validation slice (carved from the
    fit's own training data, so no leakage) with best-weight restore — the MLP
    is neither under- nor over-trained.
  * Everything seeded for reproducibility; CPU, single-thread (the sandbox).
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)


class _MLPNet(nn.Module):
    """Linear -> BatchNorm -> ReLU -> Dropout blocks, then a single logit head."""
    def __init__(self, in_dim, hidden_layers, dropout):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden_layers:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(),
                       nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)   # raw logits


class MLPClassifierSk(ClassifierMixin, BaseEstimator):
    """sklearn-compatible wrapper around _MLPNet.

    ClassifierMixin must precede BaseEstimator so the estimator-tag system marks
    this as a classifier; otherwise probability-based scorers (average_precision)
    reject predict_proba during cross-validation and every fold scores nan.

    Parameters are stored verbatim so BaseEstimator's get_params/set_params (and
    therefore GridSearchCV cloning) work without extra code.
    """
    _estimator_type = "classifier"
    def __init__(self, hidden_layers=(128, 64), dropout=0.3, lr=1e-3,
                 weight_decay=1e-4, batch_size=256, max_epochs=100, patience=8,
                 pos_weight=1.0, val_fraction=0.15, random_state=0):
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.pos_weight = pos_weight
        self.val_fraction = val_fraction
        self.random_state = random_state

    def _seed(self):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

    def fit(self, X, y):
        self._seed()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(np.float32)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]

        # internal stratified split for early stopping (inside this fit only)
        Xtr, Xval, ytr, yval = train_test_split(
            X, y, test_size=self.val_fraction, random_state=self.random_state,
            stratify=y)
        Xtr_t = torch.from_numpy(Xtr); ytr_t = torch.from_numpy(ytr)
        Xval_t = torch.from_numpy(Xval); yval_t = torch.from_numpy(yval)

        self.model_ = _MLPNet(self.n_features_in_, tuple(self.hidden_layers),
                              self.dropout)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(float(self.pos_weight)))

        gen = torch.Generator().manual_seed(self.random_state)
        n = Xtr_t.shape[0]
        best_val, best_state, wait = float("inf"), None, 0

        for _ in range(self.max_epochs):
            self.model_.train()
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                if idx.numel() < 2:      # BatchNorm needs >1 sample
                    continue
                opt.zero_grad()
                loss = loss_fn(self.model_(Xtr_t[idx]), ytr_t[idx])
                loss.backward()
                opt.step()

            # validation loss for early stopping
            self.model_.eval()
            with torch.no_grad():
                vloss = loss_fn(self.model_(Xval_t), yval_t).item()
            if vloss < best_val - 1e-5:
                best_val, best_state, wait = vloss, \
                    {k: v.clone() for k, v in self.model_.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.best_val_loss_ = best_val
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        self.model_.eval()   # eval mode: BatchNorm uses running stats, no dropout
        with torch.no_grad():
            p1 = torch.sigmoid(self.model_(torch.from_numpy(X))).numpy()
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_mlp(pos_weight=1.0, **overrides):
    """Pipeline(dense preprocessor -> MLP) — same contract as the other models."""
    from sklearn.pipeline import Pipeline
    from preprocess import make_dense_preprocessor
    params = dict(pos_weight=pos_weight)
    params.update(overrides)
    return Pipeline([("pre", make_dense_preprocessor()),
                     ("clf", MLPClassifierSk(**params))])
