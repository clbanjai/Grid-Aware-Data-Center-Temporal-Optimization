"""
share_varying_rolling_covariance.py

Moving-average covariance of (delta pi_t, delta lambda_t) over time, one line
per renewable-share scenario on a shared axis.

Inputs
------
Every `julia files/bus_signals_share_<SS>.csv` file produced by
`ShareVaryingCovariance.jl`.  Each CSV has columns
    Day, Hour, lmp_<bus>, lme_<bus>    (all 73 RTS-GMLC buses)
for hours 1..24 of every August day.

Output
------
`share_varying_rolling_covariance.png`  —  two stacked panels:
    (a) first-difference covariance Cov(delta pi, delta lambda)  — the
        theoretically relevant quantity for the two-period block-and-index
        problem (matches share_varying_gaussian.py's coordinates).
    (b) levels covariance Cov(pi_t, lambda_t) — the empirical LMP-LME
        correlation that the "Negative LMP-LMCE Correlation" subsection of
        the theory discusses.

Method
------
For each share, for each of the 73 buses, compute a rolling covariance over
a `WINDOW_HOURS`-wide trailing window.  Then average the 73 per-bus
traces into a single network-wide trace per share.  All share traces are
drawn on one axis so the VRE-share dependence is immediate.

Rationale for WINDOW_HOURS = 72 (3 days): wide enough to damp the diurnal
price/emissions cycle but narrow enough to resolve weather- and load-driven
swings inside the month.  Easily retuned at the top of the file.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Silence harmless "mean of empty slice" warnings from the first few hours of
# each share's trace where the rolling window has not yet filled.
warnings.filterwarnings("ignore",
    message="Mean of empty slice",     category=RuntimeWarning)
warnings.filterwarnings("ignore",
    message="Degrees of freedom <= 0", category=RuntimeWarning)

# ─── Style ───────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'text.usetex': False,
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'axes.labelsize': 12,
    'font.size': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
})

# ─── Configuration ───────────────────────────────────────────────────────────
HERE         = Path(__file__).resolve().parent
DATA_DIR     = HERE / "julia files"
OUT_PATH     = HERE / "share_varying_rolling_covariance.png"
WINDOW_HOURS = 72           # rolling window length (3 days)
T_PER_DAY    = 24
# "Failed OPF" LMP sentinel: any LMP below this is treated as missing.
LMP_FLOOR    = -500.0

# ─── Discover every share CSV currently on disk ──────────────────────────────
_PATTERN = re.compile(r"^bus_signals_share_(\d{2})\.csv$")

def discover_share_files() -> dict[int, Path]:
    found: dict[int, Path] = {}
    for p in sorted(DATA_DIR.glob("bus_signals_share_*.csv")):
        m = _PATTERN.match(p.name)
        if m:
            found[int(m.group(1))] = p
    return dict(sorted(found.items()))

share_files = discover_share_files()
if not share_files:
    raise SystemExit(f"No bus_signals_share_*.csv files found in {DATA_DIR}")
shares = sorted(share_files.keys())
print(f"Found {len(shares)} share CSVs: {shares}")

# ─── Per-share rolling covariance computation ────────────────────────────────
def load_and_roll(path: Path, window: int) -> dict:
    """Load one share CSV and return dict of rolling covariance traces."""
    df = pd.read_csv(path)
    df = df.sort_values(["Day", "Hour"]).reset_index(drop=True)

    # Global hour index (0..743) so we can detect broken consecutive pairs.
    h_idx = (df["Day"] - df["Day"].min()) * T_PER_DAY + (df["Hour"] - 1)
    df["h"] = h_idx.astype(int)
    hdiff = df["h"].diff().values  # NaN at row 0; else integer gap

    lmp_cols = [c for c in df.columns if c.startswith("lmp_")]
    bus_ids  = sorted(int(c.split("_")[1]) for c in lmp_cols)

    n_rows = len(df)
    n_bus  = len(bus_ids)
    diff_cov = np.full((n_bus, n_rows), np.nan)
    lvl_cov  = np.full((n_bus, n_rows), np.nan)
    min_pd   = max(window // 2, 8)

    for i, b in enumerate(bus_ids):
        lmp = df[f"lmp_{b}"].astype(float).copy()
        lme = df[f"lme_{b}"].astype(float).copy()

        # Mask OPF-failure placeholders.
        bad = lmp.isna() | lme.isna() | (lmp < LMP_FLOOR)
        lmp[bad] = np.nan
        lme[bad] = np.nan

        # First differences — only kept across a consecutive-hour pair.
        dpi = lmp.diff()
        dla = lme.diff()
        broken = (hdiff != 1)
        dpi[broken] = np.nan
        dla[broken] = np.nan

        diff_cov[i, :] = dpi.rolling(window, min_periods=min_pd).cov(dla).values
        lvl_cov[i, :]  = lmp.rolling(window, min_periods=min_pd).cov(lme).values

    return dict(
        h         = df["h"].values,
        day_float = df["h"].values / T_PER_DAY + 1.0,    # day 1 == hours 0..23
        diff_mean = np.nanmean(diff_cov, axis=0),
        lvl_mean  = np.nanmean(lvl_cov,  axis=0),
        n_buses   = n_bus,
        n_rows    = n_rows,
    )

print(f"Computing rolling covariance (window = {WINDOW_HOURS} h = "
      f"{WINDOW_HOURS / T_PER_DAY:.1f} days) per share...")
results = {s: load_and_roll(path, WINDOW_HOURS)
           for s, path in share_files.items()}

for s in shares:
    r = results[s]
    valid = np.isfinite(r["diff_mean"]).sum()
    print(f"  share {s:>3}%  rows={r['n_rows']:3d}  buses={r['n_buses']:2d}  "
          f"valid={valid:3d}")

# ─── Plot: two-panel figure, one line per share ──────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.5), sharex=True)
fig.patch.set_facecolor("white")
ax_diff, ax_lvl = axes

cmap        = plt.cm.viridis
norm        = plt.Normalize(vmin=min(shares), vmax=max(shares))
share_color = {s: cmap(norm(s)) for s in shares}

for s in shares:
    r = results[s]
    c = share_color[s]
    ax_diff.plot(r["day_float"], r["diff_mean"], lw=1.6, color=c, label=f"{s}%")
    ax_lvl.plot(r["day_float"],  r["lvl_mean"],  lw=1.6, color=c, label=f"{s}%")

for ax in axes:
    ax.axhline(0, color="#888", lw=0.8)
    ax.grid(True, alpha=0.25, lw=0.4)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
        sp.set_color("#999")

ax_diff.set_ylabel(
    r"$\mathrm{Cov}(\delta\pi,\ \delta\lambda)$"
    "\n"
    "rolling, network-mean",
    fontsize=11)
ax_diff.set_title(
    "(a)  First-difference covariance  — "
    r"$\delta\pi_t = \mathrm{LMP}_t - \mathrm{LMP}_{t-1},\ "
    r"\delta\lambda_t = \mathrm{LME}_t - \mathrm{LME}_{t-1}$",
    loc="left", fontsize=10)

ax_lvl.set_ylabel(
    r"$\mathrm{Cov}(\pi_t,\ \lambda_t)$"
    "\n"
    "rolling, network-mean",
    fontsize=11)
ax_lvl.set_title(
    r"(b)  Levels covariance  —  empirical $\mathrm{Cov}(\pi_t,\lambda_t)$",
    loc="left", fontsize=10)
ax_lvl.set_xlabel("Day of August", fontsize=11)
ax_lvl.set_xticks(np.arange(1, 32, 2))
ax_lvl.set_xlim(1, 31)

# Single legend shared across both panels, ordered low → high share.
handles = [Line2D([0], [0], color=share_color[s], lw=2.2, label=f"{s}%")
           for s in shares]
leg = fig.legend(handles=handles, title="VRE share",
                 loc="center right", bbox_to_anchor=(1.01, 0.5),
                 ncol=1, fontsize=9, title_fontsize=10, frameon=True)
leg.get_frame().set_linewidth(0.4)

fig.suptitle(
    f"Rolling {WINDOW_HOURS}-hour covariance of LMP/LME, "
    f"averaged across all {results[shares[0]]['n_buses']} RTS-GMLC buses  —  August",
    fontsize=12, y=0.995)
fig.tight_layout(rect=(0, 0, 0.93, 0.97))
fig.savefig(OUT_PATH, dpi=180, bbox_inches="tight", facecolor="white")
print(f"Saved {OUT_PATH.name}")

plt.show()
print("Done.")
