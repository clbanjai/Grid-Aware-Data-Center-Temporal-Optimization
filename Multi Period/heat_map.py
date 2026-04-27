import numpy as np
import matplotlib.pyplot as plt

# ── parameters ────────────────────────────────────────────────────────────────
pi2   = 1.0
N     = 300
pi1   = np.linspace(0, 3, N)
r     = np.linspace(0, 200, N)
PI1, R = np.meshgrid(pi1, r)

configs = [
    {"L1": 20, "L2": 80, "title": "Back-loaded\n$L_1 = 20,\\ L_2 = 80$"},
    {"L1": 50, "L2": 50, "title": "Symmetric\n$L_1 = L_2 = 50$"},
    {"L1": 80, "L2": 20, "title": "Front-loaded\n$L_1 = 80,\\ L_2 = 20$"},
]
# ── plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))

cmap = plt.cm.coolwarm  # clean diverging, zero = white

for ax, cfg in zip(axes, configs):
    L1, L2 = cfg["L1"], cfg["L2"]

    delta = (2 * pi2 * (L1 + L2) - R) / (2 * (PI1 + pi2)) - L1
    abs_max = np.max(np.abs(delta))

    im = ax.imshow(
        delta,
        origin="lower",
        extent=[pi1.min(), pi1.max(), r.min(), r.max()],
        aspect="auto",
        cmap=cmap,
        vmin=-abs_max,
        vmax=abs_max,
    )

    # no-deviation boundary
    r_boundary = 2 * (pi2 * L2 - pi1 * L1)
    mask = (r_boundary >= 0) & (r_boundary <= 200)
    ax.plot(pi1[mask], r_boundary[mask],
            color="black", linewidth=1.5,
            linestyle="--", label="no deviation")

    ax.set_title(cfg["title"], fontsize=11, pad=10)
    ax.set_xlabel("$\\pi_1$", fontsize=11)
    ax.set_ylabel("$r$",      fontsize=11)

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("$\\Delta u_1$", fontsize=9)

    ax.text(0.05, 0.93, "front-load", transform=ax.transAxes,
            fontsize=8, color="black", alpha=0.7)
    ax.text(0.05, 0.05, "back-load",  transform=ax.transAxes,
            fontsize=8, color="black", alpha=0.7)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.4)

fig.suptitle(
    "Deviation $\\Delta u_1$ as a function of $\\pi_1$ and $r$\n"
    "$\\pi_2 = 1$ fixed",
    fontsize=13, y=1.02
)

plt.tight_layout()
plt.savefig("heatmap_deviation.png", dpi=180, bbox_inches="tight")
print("Saved to heatmap_deviation.png")
plt.show()