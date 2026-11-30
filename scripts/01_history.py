"""Chapter 1: the Gabor atom, Gabor's elementary signal from 1946.

Figures:
    01_gabor_atom.png        real part, imaginary part and envelope; and the spectrum
    01_uncertainty.png       sigma_t * sigma_f is fixed: narrow in time = wide in frequency
    01_information_diagram.png  Gabor's time-frequency plane tiled by logons
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

import gabor as G

G.setup_style()
print("Chapter 1")

# Work in normalised units here: time in microseconds, frequency in MHz.
fs = 200.0  # samples per microsecond (i.e. 200 MHz), fine enough for smooth curves
f0 = 5.0  # MHz
sigma_t = 0.25  # microseconds

# --------------------------------------------------------------------------- #
# Figure 1: one Gabor atom
# --------------------------------------------------------------------------- #
t, g = G.gabor_atom(fs, f0, sigma_t, norm="energy", n_sigmas=5)
envelope = np.abs(g)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.2))
ax1.plot(t, g.real, color=G.BLUE, label="real part (even, cosine)")
ax1.plot(t, g.imag, color=G.ORANGE, label="imaginary part (odd, sine)")
ax1.plot(t, envelope, color=G.TEXT2, lw=1, ls="--", label="Gaussian envelope")
ax1.plot(t, -envelope, color=G.TEXT2, lw=1, ls="--")
ax1.set(title="A Gabor atom in time", xlabel="time (µs)", ylabel="amplitude")
ax1.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=3, fontsize=8)

f, H = G.frequency_response(g, fs, n_fft=1 << 14)
ax2.plot(f, np.abs(H) / np.abs(H).max(), color=G.BLUE)
ax2.axvline(f0, color=G.TEXT2, lw=0.8, ls=":")
ax2.annotate(f"f₀ = {f0:g} MHz", (f0, 1.0), xytext=(8, -4), textcoords="offset points", color=G.TEXT)
ax2.set(title="...and in frequency: a Gaussian bump at f₀ only", xlabel="frequency (MHz)",
        ylabel="|G(f)| (normalised)", xlim=(-12, 12))
G.save(fig, "01_gabor_atom.png")

# --------------------------------------------------------------------------- #
# Figure 2: the uncertainty trade-off, checked numerically
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(2, 3, figsize=(10, 4.6), sharey="row")
for col, st in enumerate([0.1, 0.25, 0.6]):
    t, g = G.gabor_atom(fs, f0, st, norm="energy", n_sigmas=6)
    f, H = G.frequency_response(g, fs, n_fft=1 << 15)
    # RMS widths computed from |g|^2 and |G|^2 as probability densities
    pt = np.abs(g) ** 2 / np.sum(np.abs(g) ** 2)
    pf = np.abs(H) ** 2 / np.sum(np.abs(H) ** 2)
    st_meas = np.sqrt(np.sum(pt * t**2))
    fbar = np.sum(pf * f)
    sf_meas = np.sqrt(np.sum(pf * (f - fbar) ** 2))
    product = st_meas * sf_meas

    axes[0, col].plot(t, g.real, color=G.BLUE)
    axes[0, col].plot(t, np.abs(g), color=G.TEXT2, lw=1, ls="--")
    axes[0, col].set(title=f"envelope σ = {st:g} µs", xlim=(-2, 2), xlabel="time (µs)")
    axes[1, col].plot(f, np.abs(H) / np.abs(H).max(), color=G.BLUE)
    axes[1, col].set(title=f"RMS widths {st_meas:.3f} µs × {sf_meas:.3f} MHz", xlim=(-2, 12), xlabel="frequency (MHz)")
    axes[1, col].text(0.03, 0.85, f"product = {product:.4f}\n1/4π   = {1/(4*np.pi):.4f}",
                      transform=axes[1, col].transAxes, fontsize=8, color=G.TEXT, family="monospace")
    print(f"  sigma_t={st_meas:.3f} us  sigma_f={sf_meas:.4f} MHz  product={product:.5f}  1/4pi={1/(4*np.pi):.5f}")
axes[0, 0].set_ylabel("real part")
axes[1, 0].set_ylabel("|G(f)|")
fig.suptitle("Squeeze the atom in time and it spreads in frequency; the product never changes",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95))
G.save(fig, "01_uncertainty.png")

# --------------------------------------------------------------------------- #
# Figure 3: Gabor's information diagram
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
T, F = 4.0, 4.0  # extent of the plane (arbitrary units)
for ax, (dt, title) in zip(axes, [(0.5, "short atoms"), (1.0, "square cells"), (2.0, "long atoms")]):
    df = 1.0 / dt  # Gabor's cells have area dt * df = 1
    for tc in np.arange(dt / 2, T, dt):
        for fc in np.arange(df / 2, F, df):
            ax.add_patch(plt.Rectangle((tc - dt / 2, fc - df / 2), dt, df, fill=False, ec=G.GRID, lw=1))
            ax.add_patch(Ellipse((tc, fc), dt * 0.7, df * 0.7, fc=G.BLUE, alpha=0.25, ec=G.BLUE, lw=0.8))
    ax.set(xlim=(0, T), ylim=(0, F), title=f"{title}: Δt = {dt:g}, Δf = {df:g}", xlabel="time")
    ax.set_aspect("equal")
    ax.grid(False)
axes[0].set_ylabel("frequency")
fig.suptitle("The information diagram: every logon occupies one cell of area Δt·Δf = 1",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
G.save(fig, "01_information_diagram.png")
