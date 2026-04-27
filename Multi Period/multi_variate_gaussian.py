import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Ellipse

plt.rcParams.update({
    'text.usetex': False,
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'axes.labelsize': 12,
    'font.size': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
})

L      = 5.0
r      = 40.0
pi_bar = 20.0
threshold = r / (2 * L)

lim_x, lim_y = 25.0, 0.65
nx, ny = 600, 600
d_pi     = np.linspace(-lim_x, lim_x, nx)
d_lambda = np.linspace(-lim_y, lim_y, ny)
XX, YY   = np.meshgrid(d_pi, d_lambda)

deviation   = (r / 2 - L * XX) / (2 * pi_bar)
delta_total = -(YY * deviation)

brown = np.array([0.50, 0.20, 0.04])
white = np.array([1.00, 1.00, 1.00])
green = np.array([0.10, 0.45, 0.10])

def make_bwg(n=512):
    cols = np.zeros((n, 3))
    h = n // 2
    for i in range(h):
        t = i / h
        cols[i] = (1 - t) * brown + t * white
    for i in range(h, n):
        t = (i - h) / h
        cols[i] = (1 - t) * white + t * green
    return mcolors.LinearSegmentedColormap.from_list('bwg', cols)

cmap = make_bwg()
vabs = np.percentile(np.abs(delta_total), 98)
norm = mcolors.Normalize(vmin=-vabs, vmax=vabs)

def draw_ellipse(ax, mean, cov, n_std, **kwargs):
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(vals)
    e = Ellipse(xy=mean, width=width, height=height, angle=angle, **kwargs)
    ax.add_patch(e)

# ── Distribution parameters ───────────────────────────────────────────────────
mu = np.array([3.0, 0.08])
sigma_pi  = 10.0
sigma_lam = 0.22

cov_vals = [-0.7 * sigma_pi * sigma_lam,
             0.0,
             0.7 * sigma_pi * sigma_lam]

# Compute E[Delta] numerically for each case via Monte Carlo
def compute_E_delta(cov_val, n=200000):
    cov_mat = np.array([[sigma_pi**2, cov_val],
                        [cov_val,     sigma_lam**2]])
    samples = np.random.multivariate_normal(mu, cov_mat, n)
    dp, dl = samples[:, 0], samples[:, 1]
    dev = (r / 2 - L * dp) / (2 * pi_bar)
    return np.mean(-(dl * dev))

np.random.seed(0)
E_deltas = [compute_E_delta(c) for c in cov_vals]

# Subtitle: sign of integrand and numerical E[Delta]
def integrand_sign_str(cov_val, E_d):
    cov_sign = '>' if cov_val > 0 else ('<' if cov_val < 0 else '=')
    ed_sign  = '< 0' if E_d > 0 else ('> 0' if E_d < 0 else '= 0')
    cov_str  = f'{cov_val:+.2f}'
    return (f'$\\mathrm{{Cov}}(\\delta\\lambda, \\delta\\pi) {cov_sign} 0$',
            f'$\\mathbb{{E}}[\\Delta] {ed_sign}$  (emissions {"decrease" if E_d > 0 else "increase"})')

fig, axes = plt.subplots(1, 3, figsize=(14, 5.4),
                         sharey=True, sharex=True)
fig.patch.set_facecolor('white')

for idx, (ax, cov_val, E_d) in enumerate(zip(axes, cov_vals, E_deltas)):
    ax.set_facecolor('white')

    im = ax.imshow(delta_total,
                   extent=[-lim_x, lim_x, -lim_y, lim_y],
                   origin='lower', aspect='auto',
                   cmap=cmap, norm=norm,
                   interpolation='bilinear', zorder=1)

    ax.axhline(0,         color='black', linewidth=0.9, zorder=3)
    ax.axvline(0,         color='black', linewidth=0.9, zorder=3)
    ax.axvline(threshold, color='#333333', linewidth=1.4,
               linestyle='--', zorder=4)

    # Ellipses
    cov_mat = np.array([[sigma_pi**2, cov_val],
                        [cov_val,     sigma_lam**2]])
    draw_ellipse(ax, mu, cov_mat, n_std=1.0,
                 facecolor='#222222', alpha=0.12, zorder=5)
    draw_ellipse(ax, mu, cov_mat, n_std=2.0,
                 facecolor='none', edgecolor='#222222',
                 linewidth=1.6, linestyle='-', alpha=0.85, zorder=5)

    # Mean marker
    ax.plot(*mu, 'o', color='#222222', markersize=4.5, zorder=7)

    # Front/Back headers on every panel
    thresh_frac = (threshold - (-lim_x)) / (2 * lim_x)
    ax.text(thresh_frac / 2, 0.97, 'Front-loading',
            transform=ax.transAxes, ha='center', va='top',
            fontsize=9, fontweight='bold', color='#222222')
    ax.text(thresh_frac + (1 - thresh_frac) / 2, 0.97, 'Back-loading',
            transform=ax.transAxes, ha='center', va='top',
            fontsize=9, fontweight='bold', color='#222222')

    # No-shift deadzone annotation — only on leftmost panel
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
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
        ax.text(text_x, text_y - 0.02, r'$\delta\pi = \dfrac{r}{2L}$',
                fontsize=9, color='#333333', ha='center', va='top',
                zorder=6,
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))

    # Subtitle: two lines — cov value and E[Delta] sign
    cov_line, ed_line = integrand_sign_str(cov_val, E_d)
    ed_color = '#7B1A00' if E_d > 0 else '#1A5C1A'
    ax.set_title(cov_line + '\n' + ed_line,
                 fontsize=9, pad=6, linespacing=1.8,
                 color='#222222')
    # Recolor the E[Delta] line by patching after title set
    # (easier to just use two text calls below the axes instead)

    ax.set_xlabel(r'$\delta\pi$', fontsize=13)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color('#999999')
    ax.tick_params(labelsize=9)

axes[0].set_ylabel(r'$\delta\lambda$', fontsize=13)

# Colorbar
cbar_ax = fig.add_axes([0.92, 0.14, 0.016, 0.68])
cb = fig.colorbar(im, cax=cbar_ax)
cb.set_label(r'$\Delta$ emissions (tCO$_2$)', fontsize=9.5)
cb.ax.tick_params(labelsize=8)
cb.set_ticks([-vabs, 0, vabs])
cb.set_ticklabels(['Increase', '0', 'Decrease'])
cb.outline.set_linewidth(0.5)

fig.suptitle(r'Block-and-Index: joint distribution $(\delta\pi, \delta\lambda)$ overlaid on emissions impact',
             fontsize=11, fontweight='normal', x=0.46, y=1.03)

plt.subplots_adjust(left=0.06, right=0.91, wspace=0.06)
plt.show()
print("Done.")