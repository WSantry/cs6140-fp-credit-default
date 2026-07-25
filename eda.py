"""eda.py: Dataset figures for exploratory data analysis."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data

BLUE = "#1F618D"

X, y, df = data.load_credit_data(report=False)
tgt = data.TARGET_COL

# Default rate by recent repayment status
rate = df.groupby("PAY_0")[tgt].agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(rate.index, rate["mean"], color=BLUE)
ax.axhline(y.mean(), ls="--", color="k", label=f"overall {y.mean():.1%}")
ax.set_xlabel("PAY_0 (months of payment delay; -2..-1 = paid/no-use)")
ax.set_ylabel("default rate")
ax.set_title("Default rate rises sharply with recent delay (PAY_0)")
ax.legend()
fig.tight_layout()
fig.savefig("fig_eda_pay0.png", dpi=120)
plt.close(fig)

# Numeric correlation heatmap.
corr = X[data.NUMERIC_COLS].corr()
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
ax.set_yticks(range(len(corr)), corr.columns, fontsize=7)
ax.set_title("Numeric feature correlations (note BILL_AMT block collinearity)")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig("fig_eda_corr.png", dpi=120)
plt.close(fig)

# Default rate by credit-limit decile.
dfl = df.copy()
dfl["limit_decile"] = pd.qcut(
    dfl["LIMIT_BAL"],
    10,
    labels=False,
    duplicates="drop",
)
lr = dfl.groupby("limit_decile")[tgt].mean()
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(lr.index + 1, lr.values, "o-", color=BLUE)
ax.axhline(y.mean(), ls="--", color="k", label=f"overall {y.mean():.1%}")
ax.set_xlabel("credit-limit decile (1=lowest)")
ax.set_ylabel("default rate")
ax.set_title("Higher credit limit -> lower default rate")
ax.legend()
fig.tight_layout()
fig.savefig("fig_eda_limit.png", dpi=120)
plt.close(fig)

print("PAY_0 default rates:\n", (rate["mean"] * 100).round(1).to_string())
print("\nlimit-decile default rates (%):\n", (lr * 100).round(1).to_string())
print(
    "\nmax |corr| among BILL_AMT cols:",
    round(
        corr.loc[
            [c for c in corr if c.startswith("BILL")],
            [c for c in corr if c.startswith("BILL")],
        ]
        .where(lambda d: d < 1)
        .max()
        .max(),
        3,
    ),
)