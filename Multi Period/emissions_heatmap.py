import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

plt.rcParams.update({
    'text.usetex': False,
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'axes.labelsize': 13,
    'font.size': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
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

# New piecewise deviation: u1* - L1
deviation = np.zeros_like(XX)

# Back-loading: L*d_pi > r/2
backload = L * XX > r / 2
deviation[backload] = (r / 2 - L * XX[backload]) / (2 * pi_bar)

# Front-loading: L*d_pi < -r/2
frontload = L * XX < -r / 2
deviation[frontload] = (-r / 2 - L * XX[frontload]) / (2 * pi_bar)

# No-shift region remains zero
noshift = np.abs(L * XX) <= r / 2
deviation[noshift] = 0.0

# Emissions change
delta_total = -YY * deviation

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

fig, ax = plt.subplots(figsize=(7, 6.2))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

im = ax.imshow(
    delta_total,
    extent=[-lim_x, lim_x, -lim_y, lim_y],
    origin='lower',
    aspect='auto',
    cmap=cmap,
    norm=norm,
    interpolation='bilinear',
    zorder=1
)

ax.axhline(0, color='black', linewidth=1.0, zorder=3)
ax.axvline(0, color='black', linewidth=1.0, zorder=3)

# Deadzone boundaries
ax.axvline(-threshold, color='#333333', linewidth=1.6, linestyle='--', zorder=4)
ax.axvline(threshold,  color='#333333', linewidth=1.6, linestyle='--', zorder=4)

# Region labels
left_frac  = (-threshold - (-lim_x)) / (2 * lim_x)
right_frac = (threshold - (-lim_x)) / (2 * lim_x)

ax.text(left_frac / 2, 0.97, 'Front-loading',
        transform=ax.transAxes, ha='center', va='top',
        fontsize=11, fontweight='bold', color='#222222')

ax.text((left_frac + right_frac) / 2, 0.97, 'No shifting',
        transform=ax.transAxes, ha='center', va='top',
        fontsize=11, fontweight='bold', color='#222222')

ax.text(right_frac + (1 - right_frac) / 2, 0.97, 'Back-loading',
        transform=ax.transAxes, ha='center', va='top',
        fontsize=11, fontweight='bold', color='#222222')

# Deadzone annotation
ann_x_data = threshold + lim_x * 0.12
ann_y_data = lim_y * 0.78

ax.annotate('',
            xy=(threshold, lim_y * 0.52),
            xytext=(ann_x_data, ann_y_data - 0.04),
            arrowprops=dict(arrowstyle='->', color='#333333', lw=0.9),
            zorder=6)

ax.text(ann_x_data, ann_y_data + 0.01,
        'No-shift deadzone',
        fontsize=9.5, color='#333333',
        ha='left', va='bottom', zorder=6)

ax.text(ann_x_data, ann_y_data - 0.03,
        r'$|\delta\pi| \leq \frac{r}{2L}$',
        fontsize=10.5, color='#333333',
        ha='left', va='top', zorder=6)

cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label(r'$\Delta$ emissions (tCO$_2$)', fontsize=10)
cb.ax.tick_params(labelsize=8)
cb.set_ticks([-vabs, 0, vabs])
cb.set_ticklabels(['Increase', '0', 'Decrease'])
cb.outline.set_linewidth(0.5)

ax.set_xlabel(r'$\delta\pi$', fontsize=14)
ax.set_ylabel(r'$\delta\lambda$', fontsize=14)
ax.set_xlim(-lim_x, lim_x)
ax.set_ylim(-lim_y, lim_y)
ax.tick_params(labelsize=10)

ax.set_title(
    r'Block-and-Index: piecewise emissions impact in $(\delta\pi,\,\delta\lambda)$ space',
    fontsize=11,
    fontweight='normal',
    loc='left',
    pad=8
)

for spine in ax.spines.values():
    spine.set_linewidth(0.6)
    spine.set_color('#999999')

plt.savefig("emissions_heatmap_symmetric.png")
plt.tight_layout()
plt.show()
print("Done.")