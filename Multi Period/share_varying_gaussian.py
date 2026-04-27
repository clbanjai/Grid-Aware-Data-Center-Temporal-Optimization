"""
share_varying_gaussian.py

Data-driven analogue of `multi_variate_gaussian.py`.

For a representative bus (bus 218 of the RTS-GMLC case) we read the hourly
(LMP, LME) signals that the Julia sweep `ShareVaryingCovariance.jl` produced
for four renewable-capacity shares (10%, 20%, 50%, 70%), and build two
figures:

Figure 1 — how the joint second-moment structure of (LMP, LME) evolves with
           renewable share: standard deviations, covariance, correlation.

Figure 2 — the analytical block-and-index emissions heatmap, with one panel
           per share.  Each panel overlays a bivariate Gaussian (1σ and 2σ
           contours) fitted from the empirical (lmp, lme) sample for that
           share, centred at the empirical mean.

Coordinates.  Consistent with the block-and-index interpretation (where the
trader compares prices/emissions between two consecutive delivery periods),
we use hour-to-hour first differences:

        δπ_t = LMP_t − LMP_{t-1},   δλ_t = LME_t − LME_{t-1}.

Differences are taken only across *truly consecutive* hours within each
share scenario, so invalid / missing hours never produce a spurious δ.
The mean of each (δπ, δλ) sample is therefore close to zero and what
changes across shares is primarily the covariance structure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Ellipse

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
HERE        = Path(__file__).resolve().parent
DATA_DIR    = HERE / "julia files"
BUS_ID      = 218               # representative bus
SHARES      = [10, 20, 50, 70]  # renewable-capacity shares (percent)
T_PER_DAY   = 24                # hours per day in the CSVs

# Theoretical block-and-index parameters (kept consistent with the original
# `multi_variate_gaussian.py` so the heatmap is directly comparable).
L       = 5.0
r       = 40.0
pi_bar  = 20.0
threshold = r / (2 * L)          # no-shift deadzone in δπ

# ─── Load per-share (LMP, LME) samples for the chosen bus ────────────────────
def load_share(share: int) -> pd.DataFrame:
    """Return hourly (Day, Hour, lmp, lme) samples for `BUS_ID` at `share`.

    Solver-failure rows (NaN in either field, or the large-negative
    infeasibility-penalty LMP) are flagged with NaN so they propagate into
    any first difference that would otherwise straddle them, letting the
    differencing step drop those pairs cleanly.
    """
    path = DATA_DIR / f"bus_signals_share_{share:02d}.csv"
    df = pd.read_csv(path, usecols=["Day", "Hour",
                                    f"lmp_{BUS_ID}", f"lme_{BUS_ID}"])
    df = df.rename(columns={f"lmp_{BUS_ID}": "lmp",
                            f"lme_{BUS_ID}": "lme"})
    df = df.sort_values(["Day", "Hour"]).reset_index(drop=True)

    # Global hour index so we can detect "is this row truly the hour after
    # the previous one?" later, independent of day wrap-around.
    df["h"] = (df["Day"] - df["Day"].min()) * T_PER_DAY + (df["Hour"] - 1)

    # Mark solver failures as NaN (don't drop them — we still need to know
    # they broke the chain, so no diff is computed across them).
    bad = df["lmp"].isna() | df["lme"].isna() | (df["lmp"] < -500.0)
    df.loc[bad, ["lmp", "lme"]] = np.nan
    return df

def first_differences(df: pd.DataFrame) -> pd.DataFrame:
    """Consecutive-hour first differences of (lmp, lme) for one share.

    Only hour-to-hour pairs where (i) both rows have valid data and
    (ii) the global hour index differs by exactly one are kept, so no
    δ straddles a gap left by a dropped invalid hour.
    """
    dpi = df["lmp"].diff().values
    dla = df["lme"].diff().values
    hdiff = df["h"].diff().values
    keep = (hdiff == 1) & np.isfinite(dpi) & np.isfinite(dla)
    return pd.DataFrame({"dpi": dpi[keep], "dla": dla[keep]})

raw      = {s: load_share(s) for s in SHARES}
diffs    = {s: first_differences(raw[s]) for s in SHARES}

# ─── Per-share summary statistics in (δπ, δλ) coordinates ────────────────────
def stats(df: pd.DataFrame) -> dict:
    dpi = df["dpi"].values
    dla = df["dla"].values
    C   = np.cov(dpi, dla, ddof=1)
    return dict(
        n       = len(df),
        mu      = np.array([dpi.mean(), dla.mean()]),
        cov     = C,
        std_pi  = float(np.sqrt(C[0, 0])),
        std_la  = float(np.sqrt(C[1, 1])),
        cov_pl  = float(C[0, 1]),
        corr    = float(C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])),
    )

S = {s: stats(df) for s, df in diffs.items()}

print(f"Bus {BUS_ID}: hour-to-hour first differences "
      f"(delta pi_t = LMP_t - LMP_(t-1), delta lambda_t = LME_t - LME_(t-1))")
print(f"{'share':>6} {'n':>5} {'E[dpi]':>9} {'E[dla]':>9} "
      f"{'std_pi':>7} {'std_la':>7} {'cov':>9} {'corr':>7}")
for s in SHARES:
    st = S[s]
    print(f"{s:>5}% {st['n']:>5} {st['mu'][0]:>9.3f} {st['mu'][1]:>9.4f} "
          f"{st['std_pi']:>7.3f} {st['std_la']:>7.4f} "
          f"{st['cov_pl']:>9.4f} {st['corr']:>7.3f}")

# ─── Figure 1: how moments evolve with renewable share ───────────────────────
fig1, axes1 = plt.subplots(1, 3, figsize=(13, 3.8))
fig1.patch.set_facecolor("white")

x = np.array(SHARES, dtype=float)
std_pi = np.array([S[s]['std_pi'] for s in SHARES])
std_la = np.array([S[s]['std_la'] for s in SHARES])
cov_pl = np.array([S[s]['cov_pl'] for s in SHARES])
corr   = np.array([S[s]['corr']   for s in SHARES])

# Panel A: standard deviations (two y-axes, shared x).
ax = axes1[0]
ax.plot(x, std_pi, 'o-', color='#1F4E79', lw=1.8, ms=7,
        label=r'$\sigma_{\delta\pi}$  [\$/MWh]')
ax.set_ylabel(r'$\sigma_{\delta\pi}$ (\$/MWh)', color='#1F4E79')
ax.tick_params(axis='y', colors='#1F4E79')
ax.set_xlabel("Renewable capacity share  [%]")
ax.set_xticks(SHARES)

axb = ax.twinx()
axb.plot(x, std_la, 's--', color='#7B1A00', lw=1.8, ms=7,
         label=r'$\sigma_{\delta\lambda}$  [tCO$_2$/MWh]')
axb.set_ylabel(r'$\sigma_{\delta\lambda}$ (tCO$_2$/MWh)', color='#7B1A00')
axb.tick_params(axis='y', colors='#7B1A00')

ax.set_title("Marginal spread", fontsize=10.5)
lines = ax.get_lines() + axb.get_lines()
ax.legend(lines, [ln.get_label() for ln in lines], loc='upper right',
          fontsize=8, frameon=True)

# Panel B: covariance.
ax = axes1[1]
ax.axhline(0, color='#888', lw=0.8)
ax.plot(x, cov_pl, 'o-', color='#1A5C1A', lw=1.8, ms=7)
ax.fill_between(x, 0, cov_pl,
                where=cov_pl >= 0, alpha=0.15, color='#1A5C1A', step=None)
ax.fill_between(x, 0, cov_pl,
                where=cov_pl <  0, alpha=0.15, color='#7B1A00', step=None)
ax.set_xlabel("Renewable capacity share  [%]")
ax.set_ylabel(r'$\mathrm{Cov}(\delta\pi,\ \delta\lambda)$')
ax.set_xticks(SHARES)
ax.set_title("Covariance", fontsize=10.5)

# Panel C: correlation (dimensionless, bounded in [-1, 1]).
ax = axes1[2]
ax.axhline(0, color='#888', lw=0.8)
ax.plot(x, corr, 'o-', color='#4A148C', lw=1.8, ms=7)
ax.set_xlabel("Renewable capacity share  [%]")
ax.set_ylabel(r'$\rho(\delta\pi,\ \delta\lambda)$')
ax.set_ylim(-1.05, 1.05)
ax.set_xticks(SHARES)
ax.set_title("Correlation", fontsize=10.5)

for ax in (axes1[0], axb, axes1[1], axes1[2]):
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
        sp.set_color('#999999')

fig1.suptitle(
    f"Bus {BUS_ID} "
    f"$(\\delta\\pi_t,\\ \\delta\\lambda_t)$ vs. renewable share\n"
    r"$\delta\pi_t = \mathrm{LMP}_t-\mathrm{LMP}_{t-1}$,  "
    r"$\delta\lambda_t = \mathrm{LME}_t-\mathrm{LME}_{t-1}$",
    fontsize=11, y=1.05)

fig1.tight_layout(rect=(0, 0, 1, 0.95))
out1 = HERE / "share_varying_moments.png"
fig1.savefig(out1, dpi=180, bbox_inches='tight', facecolor='white')
print(f"Saved {out1.name}")

# ─── Figure 2: heatmap + empirical Gaussian, one panel per share ─────────────
# Choose viewing window from the empirical first-difference data so every
# 2σ Gaussian ellipse is comfortably inside the frame.
all_dpi = np.concatenate([diffs[s]["dpi"].values for s in SHARES])
all_dla = np.concatenate([diffs[s]["dla"].values for s in SHARES])
pad_x, pad_y = 5.0, 0.10
lim_x = max(25.0, float(np.nanmax(np.abs(all_dpi))) + pad_x)
lim_y = max(0.65, float(np.nanmax(np.abs(all_dla))) + pad_y)

nx, ny = 600, 600
d_pi     = np.linspace(-lim_x, lim_x, nx)
d_lambda = np.linspace(-lim_y, lim_y, ny)
XX, YY   = np.meshgrid(d_pi, d_lambda)

# Theoretical emissions impact Δ = -δλ · (r/2 - L·δπ) / (2·π̄)
#   > 0  ⇒  emissions decrease (green); < 0 ⇒ emissions increase (brown).
deviation   = (r / 2 - L * XX) / (2 * pi_bar)
delta_total = -(YY * deviation)

brown = np.array([0.50, 0.20, 0.04])
white = np.array([1.00, 1.00, 1.00])
green = np.array([0.10, 0.45, 0.10])

def make_bwg(n: int = 512) -> mcolors.LinearSegmentedColormap:
    cols = np.zeros((n, 3))
    h = n // 2
    for i in range(h):
        t = i / h
        cols[i] = (1 - t) * brown + t * white
    for i in range(h, n):
        t = (i - h) / h
        cols[i] = (1 - t) * white + t * green
    return mcolors.LinearSegmentedColormap.from_list("bwg", cols)

cmap = make_bwg()
vabs = np.percentile(np.abs(delta_total), 98)
norm = mcolors.Normalize(vmin=-vabs, vmax=vabs)

def draw_ellipse(ax, mean, cov, n_std, **kwargs):
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(np.maximum(vals, 0.0))
    e = Ellipse(xy=mean, width=width, height=height, angle=angle, **kwargs)
    ax.add_patch(e)

def expected_delta(mu: np.ndarray, cov: np.ndarray) -> float:
    """E[Δ] = [L · (Cov + μπ·μλ) − (r/2) · μλ] / (2·π̄)."""
    mup, mul = mu
    c = cov[0, 1]
    return (L * (c + mup * mul) - (r / 2) * mul) / (2 * pi_bar)

n_panels = len(SHARES)
fig2, axes2 = plt.subplots(1, n_panels, figsize=(4.3 * n_panels, 5.0),
                           sharey=True, sharex=True)
if n_panels == 1:
    axes2 = np.array([axes2])
fig2.patch.set_facecolor("white")

thresh_frac = (threshold - (-lim_x)) / (2 * lim_x)

for idx, (ax, share) in enumerate(zip(axes2, SHARES)):
    st = S[share]
    ax.set_facecolor("white")

    im = ax.imshow(delta_total,
                   extent=[-lim_x, lim_x, -lim_y, lim_y],
                   origin='lower', aspect='auto',
                   cmap=cmap, norm=norm,
                   interpolation='bilinear', zorder=1)

    # Reference gridlines and the no-shift deadzone.
    ax.axhline(0,         color='black',   lw=0.9, zorder=3)
    ax.axvline(0,         color='black',   lw=0.9, zorder=3)
    ax.axvline(threshold, color='#333333', lw=1.4, ls='--', zorder=4)

    # Translucent scatter of the hour-to-hour first differences for context.
    dpi_samp = diffs[share]["dpi"].values
    dla_samp = diffs[share]["dla"].values
    ax.scatter(dpi_samp, dla_samp, s=5, c='#222222',
               alpha=0.12, linewidths=0, zorder=4.5)

    # 1σ filled + 2σ outline ellipses from the fitted Gaussian.
    draw_ellipse(ax, st['mu'], st['cov'], n_std=1.0,
                 facecolor='#222222', alpha=0.18, zorder=5)
    draw_ellipse(ax, st['mu'], st['cov'], n_std=2.0,
                 facecolor='none', edgecolor='#222222',
                 linewidth=1.6, linestyle='-', alpha=0.9, zorder=5)
    ax.plot(*st['mu'], 'o', color='#222222', markersize=4.5, zorder=7)

    # Front/back-loading headers.
    ax.text(thresh_frac / 2, 0.97, 'Front-loading',
            transform=ax.transAxes, ha='center', va='top',
            fontsize=9, fontweight='bold', color='#222222')
    ax.text(thresh_frac + (1 - thresh_frac) / 2, 0.97, 'Back-loading',
            transform=ax.transAxes, ha='center', va='top',
            fontsize=9, fontweight='bold', color='#222222')

    if idx == 0:
        text_x = threshold - lim_x * 0.30
        text_y = lim_y * 0.72
        ax.annotate('',
                    xy=(threshold, lim_y * 0.45),
                    xytext=(text_x + lim_x * 0.04, text_y - 0.06),
                    arrowprops=dict(arrowstyle='->', color='#333333', lw=0.8),
                    zorder=6)
        ax.text(text_x, text_y, 'No-shift deadzone',
                fontsize=8, color='#333333', ha='center', va='bottom',
                zorder=6,
                bbox=dict(boxstyle='round,pad=0.2', fc='white',
                          ec='none', alpha=0.85))
        ax.text(text_x, text_y - lim_y * 0.05,
                r'$\delta\pi = \dfrac{r}{2L}$',
                fontsize=9, color='#333333', ha='center', va='top',
                zorder=6,
                bbox=dict(boxstyle='round,pad=0.2', fc='white',
                          ec='none', alpha=0.85))

    # Subtitle: sample covariance and resulting E[Δ] sign.
    E_d = expected_delta(st['mu'], st['cov'])
    cov_sign = '>' if st['cov_pl'] > 0 else ('<' if st['cov_pl'] < 0 else '=')
    ed_sign  = '< 0' if E_d > 0 else ('> 0' if E_d < 0 else '= 0')
    cov_line = (f"Share {share}%   "
                f"$\\mathrm{{Cov}}(\\delta\\pi,\\delta\\lambda)"
                f"{cov_sign}0$  $({st['cov_pl']:+.3f})$")
    ed_line  = (f"$\\mathbb{{E}}[\\Delta] {ed_sign}$  "
                f"(emissions {'decrease' if E_d > 0 else 'increase'})")
    ax.set_title(cov_line + "\n" + ed_line,
                 fontsize=9, pad=6, linespacing=1.8, color='#222222')

    ax.set_xlabel(r'$\delta\pi$  (\$/MWh)', fontsize=12)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
        sp.set_color('#999999')
    ax.tick_params(labelsize=9)

axes2[0].set_ylabel(r'$\delta\lambda$  (tCO$_2$/MWh)', fontsize=12)

cbar_ax = fig2.add_axes([0.92, 0.14, 0.012, 0.70])
cb = fig2.colorbar(im, cax=cbar_ax)
cb.set_label(r'$\Delta$ emissions  (tCO$_2$)', fontsize=9.5)
cb.ax.tick_params(labelsize=8)
cb.set_ticks([-vabs, 0, vabs])
cb.set_ticklabels(['Increase', '0', 'Decrease'])
cb.outline.set_linewidth(0.5)

fig2.suptitle(
    f"Bus {BUS_ID}:  empirical Gaussian of spreads "
    r"$(\delta\pi_t,\delta\lambda_t)$ ",
    fontsize=11, x=0.46, y=1.03)

plt.subplots_adjust(left=0.05, right=0.91, wspace=0.06)
out2 = HERE / "share_varying_gaussian_heatmaps.png"
fig2.savefig(out2, dpi=180, bbox_inches='tight', facecolor='white')
print(f"Saved {out2.name}")

plt.show()
print("Done.")
