"""Charts for the v3 write-up."""
import sys, json, math
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "src")
from v3_sim import pbo

BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True})


def save(fig, n):
    fig.tight_layout(); fig.savefig(f"charts/v3_{n}.png", dpi=160, facecolor="white"); plt.close(fig)


P = pd.read_parquet("results/v3_dev_daily_R.parquet")
rob = json.load(open("results/v3_dev_robustness.json"))
ho = pd.read_csv("results/v3_holdout_candidate_daily.csv", index_col=0, parse_dates=True).candidate_R
dev = pd.read_csv("results/v3_dev_candidate_daily.csv", index_col=0, parse_dates=True).candidate_R

# 1 every trial's Sharpe, with the bar a single strategy needs after 37 trials
sr = (P.mean() / P.std() * math.sqrt(252)).sort_values()
srd = P.mean() / P.std()
g = 0.5772156649
from scipy.stats import norm
emax = srd.std() * ((1 - g) * norm.ppf(1 - 1 / 37) + g * norm.ppf(1 - 1 / (37 * math.e))) * math.sqrt(252)
fig, ax = plt.subplots(figsize=(8, 6.4))
cols = [ORANGE if k.startswith("MOM") else AQUA if k.startswith(("MB", "FILT")) else BLUE for k in sr.index]
ax.barh(range(len(sr)), sr.values, color=cols, height=.7)
ax.set_yticks(range(len(sr)), [k.replace("stop:", "").replace("exit:", "→") for k in sr.index], fontsize=8)
ax.axvline(emax, color=INK, ls="--", lw=1); ax.text(emax + .02, 1, f"expected best of 37\nby luck alone ≈ {emax:.2f}", fontsize=8.5, color=INK)
ax.axvline(0, color=INK2, lw=1)
ax.set_xlabel("Annualised Sharpe, design period 2014–2025 (P&L in risk units, after costs)")
ax.set_title("27 new strategy variants: none clears the luck bar", loc="left", color=INK)
ax.grid(axis="y", visible=False)
save(fig, "trials")

# 2 candidate equity, design and holdout
fig, ax = plt.subplots(figsize=(8, 3.8))
e1 = dev.cumsum(); e2 = e1.iloc[-1] + ho.cumsum()
ax.plot(e1.index, e1.values, color=BLUE, lw=1.8, label="Design period")
ax.plot(e2.index, e2.values, color=ORANGE, lw=1.8, label="Holdout (scored once)")
ax.set_ylabel("Cumulative R after costs"); ax.legend(frameon=False, loc="upper left")
ax.set_title("Opening-range breakout ensemble: a weak, regime-dependent effect", loc="left", color=INK)
save(fig, "candidate_equity")

# 3 parameter stability
gdict = rob["stability_grid_sharpe"]
Ls = [5, 10, 15, 20, 30, 45, 60]
fig, ax = plt.subplots(figsize=(8, 3.6))
for st, c in (("opposite", BLUE), ("mid", ORANGE)):
    ax.plot(Ls, [gdict[f"{L}|{st}"] for L in Ls], marker="o", ms=4, lw=2, color=c, label=f"stop at {'opposite side' if st == 'opposite' else 'middle'} of range")
ax.axhline(0, color=INK2, lw=1); ax.set_xlabel("Opening range length (minutes)"); ax.set_ylabel("Sharpe")
ax.legend(frameon=False); ax.set_title("Stability: the effect fades for ranges longer than 30 minutes", loc="left", color=INK)
save(fig, "stability")

# 4 costs
c = rob["costs"]
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.bar(range(4), [c[f"slip_{i}_ticks"] for i in range(4)], color=BLUE, width=.6)
ax.set_xticks(range(4), [f"{i} tick{'s' if i != 1 else ''}" for i in range(4)]); ax.set_xlabel("Slippage per fill")
ax.set_ylabel("Sharpe"); ax.set_title("Each tick of slippage costs about 0.3 of Sharpe", loc="left", color=INK); ax.grid(axis="x", visible=False)
save(fig, "costs")

# 5 PBO logits
p, lg, _ = pbo(P.values, S=16)
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.hist(lg, bins=30, color=BLUE)
ax.axvline(0, color=INK, ls="--", lw=1)
ax.set_xlabel("Logit of the in-sample winner's out-of-sample rank"); ax.set_ylabel("Splits")
ax.set_title(f"Probability of backtest overfitting: {p:.0%}", loc="left", color=INK)
save(fig, "pbo")
json.dump({"pbo_all": p, "luck_bar_sharpe": emax}, open("results/v3_pbo.json", "w"))
print("pbo", round(p, 3), "luck bar", round(emax, 3))
