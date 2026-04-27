"""
share_varying_moments_by_share.py

How the total (month-long, pooled) joint moments of (delta pi, delta lambda)
depend on renewable-capacity share.

Reads every `julia files/bus_signals_share_<SS>.csv` produced by
`ShareVaryingCovariance.jl`, and for each share computes, per bus:

    sigma(delta pi),  sigma(delta lambda),  Cov(delta pi, delta lambda),
    Corr(delta pi, delta lambda)

over the full August horizon (hour-to-hour first differences, dropped across
gaps and solver-failure rows — same masking policy as
`share_varying_gaussian.py`).  The per-bus values are then aggregated across
the 73 RTS-GMLC buses into a network mean ± network std, and plotted as
three panels against renewable share — one number per share per moment,
exactly the format of `share_varying_gaussian.py`'s Figure 1, but across the
denser 11-share grid and averaged over every bus rather than restricted to
bus 218.

Coordinates.  First differences match the two-period block-and-index setup:
    delta pi_t     = LMP_t - LMP_{t-1}
    delta lambda_t = LME_t - LME_{t-1}

Output
------
`share_varying_moments_by_share.png`
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", message="Degrees of freedom <= 0",
                        category=RuntimeWarning)
warnings.filterwarnings("ignore", message="Mean of empty slice",
                        category=RuntimeWarning)
warnings.filterwarnings("ignore", message="invalid value encountered",
                        category=RuntimeWarning)

# ─── Style ───────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'text.usetex': False,
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'axes.labelsize': 12,
    'font.size': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'axes.titlesize': 10.5,
})

# ─── Configuration ───────────────────────────────────────────────────────────
HERE        = Path(__file__).resolve().parent
DATA_DIR    = HERE / "julia files"
OUT_PATH    = HERE / "share_varying_moments_by_share.png"
T_PER_DAY   = 24
LMP_FLOOR   = -500.0      # solver-failure sentinel; below this -> NaN
REF_BUS     = 218         # overlay line for continuity with share_varying_gaussian.py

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

# ─── Per-bus month-long moments for one share ────────────────────────────────
def _clean_series(df: pd.DataFrame, bus: int):
    """Return (delta_pi, delta_lambda) arrays for one bus with broken
    consecutive-hour pairs and solver-failure rows masked."""
    lmp = df[f"lmp_{bus}"].astype(float).copy()
    lme = df[f"lme_{bus}"].astype(float).copy()
    bad = lmp.isna() | lme.isna() | (lmp < LMP_FLOOR)
    lmp[bad] = np.nan
    lme[bad] = np.nan

    dpi = lmp.diff().values
    dla = lme.diff().values

    h = (df["Day"] - df["Day"].min()) * T_PER_DAY + (df["Hour"] - 1)
    hdiff = h.diff().values
    keep = (hdiff == 1) & np.isfinite(dpi) & np.isfinite(dla)
    return dpi[keep], dla[keep]

def per_bus_moments(path: Path) -> pd.DataFrame:
    """Return a DataFrame indexed by bus_id with columns
       std_pi, std_la, cov, corr  — one row per bus, using pooled differences
       over every valid consecutive-hour pair in the month."""
    df = pd.read_csv(path)
    df = df.sort_values(["Day", "Hour"]).reset_index(drop=True)

    lmp_cols = [c for c in df.columns if c.startswith("lmp_")]
    bus_ids  = sorted(int(c.split("_")[1]) for c in lmp_cols)

    rows = []
    for b in bus_ids:
        dpi, dla = _clean_series(df, b)
        if len(dpi) < 2:
            rows.append((b, np.nan, np.nan, np.nan, np.nan, 0))
            continue
        C = np.cov(dpi, dla, ddof=1)
        std_pi = float(np.sqrt(C[0, 0]))
        std_la = float(np.sqrt(C[1, 1]))
        cov_pl = float(C[0, 1])
        denom  = std_pi * std_la
        corr   = float(cov_pl / denom) if denom > 0 else np.nan
        rows.append((b, std_pi, std_la, cov_pl, corr, len(dpi)))

    return pd.DataFrame(rows,
        columns=["bus", "std_pi", "std_la", "cov", "corr", "n"]
    ).set_index("bus")

print("Computing pooled first-difference moments per bus per share...")
per_share: dict[int, pd.DataFrame] = {}
for s, path in share_files.items():
    per_share[s] = per_bus_moments(path)
    m = per_share[s]
    print(f"  share {s:>3}%  buses={len(m):>2d}  "
          f"avg pairs={int(m['n'].mean())}  "
          f"mean std_pi={m['std_pi'].mean():.3f}  "
          f"mean cov={m['cov'].mean():+.3f}  "
          f"mean corr={m['corr'].mean():+.3f}")

# ─── Build aggregated arrays ─────────────────────────────────────────────────
x = np.array(shares, dtype=float)

def agg(moment: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mean, std, ref_bus) across buses for a given moment."""
    means, stds, refs = [], [], []
    for s in shares:
        vals = per_share[s][moment].dropna().values
        means.append(float(np.mean(vals)) if len(vals) else np.nan)
        stds .append(float(np.std (vals, ddof=1)) if len(vals) > 1 else 0.0)
        ref = per_share[s][moment].get(REF_BUS, np.nan)
        refs .append(float(ref) if ref is not None and np.isfinite(ref) else np.nan)
    return np.array(means), np.array(stds), np.array(refs)

std_pi_m, std_pi_s, std_pi_ref = agg("std_pi")
std_la_m, std_la_s, std_la_ref = agg("std_la")
cov_m,    cov_s,    cov_ref    = agg("cov")
corr_m,   corr_s,   corr_ref   = agg("corr")

# Print summary table.
print(f"\n{'share':>6}  {'std_pi':>9}  {'std_la':>9}  "
      f"{'cov':>10}  {'corr':>8}    (network mean, n_buses=73)")
for i, s in enumerate(shares):
    print(f"{s:>5}%  {std_pi_m[i]:>9.3f}  {std_la_m[i]:>9.4f}  "
          f"{cov_m[i]:>+10.4f}  {corr_m[i]:>+8.3f}")

# ─── Plot: 1 row × 3 cols, matching share_varying_gaussian.py Figure 1 ──────
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
fig.patch.set_facecolor("white")

# Colors for the two std series (match share_varying_gaussian.py).
C_PI = "#1F4E79"   # LMP-side
C_LA = "#7B1A00"   # LME-side
BAND = 0.15        # alpha for shaded ±1σ-across-buses band
MS   = 7           # marker size
LW   = 1.8

# ── Panel A: marginal spreads (dual y-axis) ─────────────────────────────────
ax = axes[0]
ax.fill_between(x, std_pi_m - std_pi_s, std_pi_m + std_pi_s,
                color=C_PI, alpha=BAND, linewidth=0)
line_pi, = ax.plot(x, std_pi_m, 'o-', color=C_PI, lw=LW, ms=MS,
                   label=r'$\sigma_{\delta\pi}$')
ax.set_ylabel(r'$\sigma_{\delta\pi}$ (\$/MWh)', color=C_PI)
ax.tick_params(axis='y', colors=C_PI)
ax.set_xlabel("Renewable capacity share  [%]")
ax.set_xticks(shares)

axb = ax.twinx()
axb.fill_between(x, std_la_m - std_la_s, std_la_m + std_la_s,
                 color=C_LA, alpha=BAND, linewidth=0)
line_la, = axb.plot(x, std_la_m, 's--', color=C_LA, lw=LW, ms=MS,
                    label=r'$\sigma_{\delta\lambda}$')
axb.set_ylabel(r'$\sigma_{\delta\lambda}$ (tCO$_2$/MWh)', color=C_LA)
axb.tick_params(axis='y', colors=C_LA)

ax.set_title("Marginal spread")
ax.legend([line_pi, line_la],
          [r'$\sigma_{\delta\pi}$', r'$\sigma_{\delta\lambda}$'],
          loc='upper left', fontsize=9, frameon=True)

# ── Panel B: covariance ─────────────────────────────────────────────────────
ax = axes[1]
ax.axhline(0, color='#888', lw=0.8)
ax.fill_between(x, cov_m - cov_s, cov_m + cov_s,
                color='#1A5C1A', alpha=BAND, linewidth=0)
ax.plot(x, cov_m, 'o-', color='#1A5C1A', lw=LW, ms=MS,
        label="network mean")
# Light dashed reference line for bus 218.
ax.plot(x, cov_ref, '^:', color='#888', lw=1.0, ms=5,
        alpha=0.9, label=f"bus {REF_BUS}")
ax.set_xlabel("Renewable capacity share  [%]")
ax.set_ylabel(r'$\mathrm{Cov}(\delta\pi,\ \delta\lambda)$')
ax.set_xticks(shares)
ax.set_title("Covariance")
ax.legend(loc='best', fontsize=8.5, frameon=True)

# ── Panel C: correlation ────────────────────────────────────────────────────
ax = axes[2]
ax.axhline(0, color='#888', lw=0.8)
ax.fill_between(x, corr_m - corr_s, corr_m + corr_s,
                color='#4A148C', alpha=BAND, linewidth=0)
ax.plot(x, corr_m, 'o-', color='#4A148C', lw=LW, ms=MS,
        label="network mean")
ax.plot(x, corr_ref, '^:', color='#888', lw=1.0, ms=5,
        alpha=0.9, label=f"bus {REF_BUS}")
ax.set_xlabel("Renewable capacity share  [%]")
ax.set_ylabel(r'$\rho(\delta\pi,\ \delta\lambda)$')
ax.set_ylim(0, 1.05)
ax.set_xticks(shares)
ax.set_title("Correlation")
ax.legend(loc='best', fontsize=8.5, frameon=True)

# ── Cosmetics ────────────────────────────────────────────────────────────────
for ax in list(axes) + [axb]:
    ax.grid(True, alpha=0.25, lw=0.4)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
        sp.set_color("#999")

fig.suptitle(
    r"Pooled first-difference moments $(\delta\pi_t,\delta\lambda_t)$ "
    r"vs. renewable capacity share"
    r"—  August",
    fontsize=11, y=1.05)

fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT_PATH, dpi=180, bbox_inches="tight", facecolor="white")
print(f"\nSaved {OUT_PATH.name}")

plt.show()
print("Done.")
