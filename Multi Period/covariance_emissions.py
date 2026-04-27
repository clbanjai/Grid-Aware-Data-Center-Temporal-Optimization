
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Plot configuration
plt.rcParams.update({
    'text.usetex': False,
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'axes.labelsize': 13,
    'font.size': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
})

# Parameters matching your second script
L      = 5.0
r      = 40.0
pi_bar = 20.0
threshold = r / (2 * L)

# Grid over EXPECTED values (Mean spreads)
lim_x, lim_y = 25.0, 0.65
nx, ny = 500, 500
E_dpi    = np.linspace(-lim_x, lim_x, nx)
E_dlam   = np.linspace(-lim_y, lim_y, ny)
XX, YY   = np.meshgrid(E_dpi, E_dlam)

def E_delta(E_dpi_g, E_dlam_g, cov):
    """
    Calculates E[Delta] where POSITIVE = INCREASE (Brown)
    E[Delta] = E[dlam]/(2*pi_bar) * (r/2 - L*E[dpi]) - L/(2*pi_bar) * Cov
    """
    averages = E_dlam_g / (2 * pi_bar) * (r / 2 - L * E_dpi_g)
    covterm  = -L / (2 * pi_bar) * cov
    return averages + covterm

# Covariance values derived from sigma_pi=10, sigma_lam=0.22, rho=0.7
sigma_pi  = 10.0
sigma_lam = 0.22
c_val = 0.7 * sigma_pi * sigma_lam

cov_vals   = [-c_val, 0.0, c_val]
cov_labels = [r'$\mathrm{Cov}(\delta\lambda, \delta\pi) < 0$',
              r'$\mathrm{Cov}(\delta\lambda, \delta\pi) = 0$',
              r'$\mathrm{Cov}(\delta\lambda, \delta\pi) > 0$']

# Colormap: Green (Negative/Decrease) to Brown (Positive/Increase)
brown = np.array([0.50, 0.20, 0.04])
white = np.array([1.00, 1.00, 1.00])
green = np.array([0.10, 0.45, 0.10])

def make_bwg_flipped(n=512):
    cols = np.zeros((n, 3))
    h = n // 2
    # 0.0 to 0.5: Green (Decrease / Negative Delta)
    for i in range(h):
        t = i / h
        cols[i] = (1 - t) * green + t * white
    # 0.5 to 1.0: Brown (Increase / Positive Delta)
    for i in range(h, n):
        t = (i - h) / h
        cols[i] = (1 - t) * white + t * brown
    return mcolors.LinearSegmentedColormap.from_list('bwg_flipped', cols)

cmap = make_bwg_flipped()

# Shared color scale
all_vals = np.concatenate([E_delta(XX, YY, c).ravel() for c in cov_vals])
vabs = np.percentile(np.abs(all_vals), 98)
norm = mcolors.Normalize(vmin=-vabs, vmax=vabs)

fig, axes = plt.subplots(1, 3, figsize=(14, 5.5), sharey=True, sharex=True)
fig.patch.set_facecolor('white')

for ax, cov, label in zip(axes, cov_vals, cov_labels):
    ax.set_facecolor('white')
    Z = E_delta(XX, YY, cov)

    im = ax.imshow(Z,
                   extent=[-lim_x, lim_x, -lim_y, lim_y],
                   origin='lower', aspect='auto',
                   cmap=cmap, norm=norm,
                   interpolation='bilinear', zorder=1)

    # Reference Axes
    ax.axhline(0, color='black', linewidth=0.8, zorder=3)
    ax.axvline(0, color='black', linewidth=0.8, zorder=3)
    
    # Threshold line (Basis spread deadzone)
    ax.axvline(threshold, color='#333333', linewidth=1.2, linestyle=':', zorder=2, alpha=0.4)

    # Zero contour: The boundary where E[Delta] = 0
    ax.contour(XX, YY, Z, levels=[0],
               colors='#333333', linewidths=1.5,
               linestyles='--', zorder=4)

    if cov == cov_vals[0]:
        ax.text(0.05, 0.92, r'$\mathbb{E}[\Delta]=0$',
                transform=ax.transAxes, fontsize=9,
                color='#333333', va='center', zorder=6,
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))

    ax.set_title(label, fontsize=10, pad=10)
    
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color('#999999')

# Labels
axes[0].set_ylabel(r'$\mathbb{E}[\delta\lambda]$', fontsize=12)
for ax in axes:
    ax.set_xlabel(r'$\mathbb{E}[\delta\pi]$', fontsize=12)

# Colorbar
cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.70])
cb = fig.colorbar(im, cax=cbar_ax)
cb.set_label(r'$\mathbb{E}[\Delta]$', fontsize=10)
cb.set_ticks([-vabs, 0, vabs])
cb.set_ticklabels(['Decrease', '0', 'Increase'])
cb.ax.tick_params(labelsize=8)

fig.suptitle(r'Expected Emissions Impact $\mathbb{E}[\Delta]$ under Block-and-Index',
             fontsize=13, y=1.02)

plt.subplots_adjust(left=0.08, right=0.90, wspace=0.08)
plt.show()
