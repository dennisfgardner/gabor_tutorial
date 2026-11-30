"""Chapter 4: Gabor filters on a real IF signal.

The real IF signal comes from complex-to-real conversion: upsample the I/Q by 2,
shift by +fs'/4, keep the real part. With fs = 25 Msps, the real IF signal runs at
fs' = 50 Msps and the band sits at fs'/4 = 12.5 MHz.

Figures:
    04_spectra.png              I/Q, real IF and broken (no shift) spectra
    04_roundtrip.png            real IF -> I/Q recovers the signal; the broken version can't
    04_gabor_on_real_if.png     complex bank on I/Q vs complex and real banks on real IF
    04_response_match.png       complex Gabor on real IF = complex Gabor on I/Q (x 1/2)
    04_real_vs_complex_ripple.png  a real Gabor filter's magnitude ripples at 2 f0
    04_mirror_leakage.png       how much of the mirror image leaks into a complex filter
    04_wisig_real_if.png        a WiSig preamble as I/Q, real IF and broken real IF
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import resample_poly
from scipy.signal.windows import blackmanharris

import gabor as G

G.setup_style()
print("Chapter 4")

fs = 25e6  # I/Q sample rate
fs_if = 2 * fs  # real IF sample rate
f_if = fs_if / 4  # where the band lands: 12.5 MHz
MHz = 1e-6
sigma_t = 0.5e-6  # same envelope as chapter 3, in seconds (25 samples at 50 Msps)

toy = G.toy_iq(fs)
real_if = G.iq_to_real_if(toy)
broken = G.iq_to_real_if(toy, shift=False)


def spectrum_db(x, fs):
    w = blackmanharris(len(x))
    X = np.fft.fftshift(np.fft.fft(x * w, 8192))
    f = np.fft.fftshift(np.fft.fftfreq(8192, 1 / fs))
    return f, G.db(X, -80)


# --------------------------------------------------------------------------- #
# Figure 1: spectra
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(3, 1, figsize=(10, 7))
f, S = spectrum_db(toy, fs)
axes[0].plot(f * MHz, S, color=G.BLUE, lw=1)
axes[0].set(title="I/Q at 25 Msps: an asymmetric spectrum (tone at +3, BPSK at −6, chirp across)",
            xlim=(-25, 25), ylim=(-80, 3), ylabel="dB")
axes[0].axvspan(-25, -12.5, color=G.GRID, zorder=0)
axes[0].axvspan(12.5, 25, color=G.GRID, zorder=0)
axes[0].text(18.75, -40, "outside\n±fs/2", ha="center", color=G.TEXT2, fontsize=8)

f, S = spectrum_db(real_if, fs_if)
axes[1].plot(f * MHz, S, color=G.BLUE, lw=1)
axes[1].set(title="real IF at 50 Msps: the band moved to +12.5 MHz, and a mirror image sits at −12.5 MHz",
            xlim=(-25, 25), ylim=(-80, 3), ylabel="dB")
for c, label in [(f_if, "band\n(+3 MHz tone → 15.5)"), (-f_if, "mirror\n(conjugate, flipped)")]:
    axes[1].axvline(c * MHz, color=G.TEXT2, lw=0.6, ls=":")
    axes[1].text(c * MHz, -72, label, ha="center", fontsize=8, color=G.TEXT)
axes[1].axvline(0, color=G.ORANGE, lw=0.8)
axes[1].text(0.4, -32, "band and mirror\nmeet only at DC\nand ±25 MHz", fontsize=8, color=G.TEXT)

f, S = spectrum_db(broken, fs_if)
axes[2].plot(f * MHz, S, color=G.ORANGE, lw=1)
axes[2].set(title="broken (no fs'/4 shift): the mirror lands on top of the band; +3 and −3 MHz are now the same",
            xlim=(-25, 25), ylim=(-80, 3), ylabel="dB", xlabel="frequency (MHz)")
fig.tight_layout()
G.save(fig, "04_spectra.png")

# --------------------------------------------------------------------------- #
# Figure 2: round trip, using a real WiSig packet
# --------------------------------------------------------------------------- #
wisig = G.load_wisig()
x = G.unit_power(G.wisig_iq(wisig, tx=0, rx=0, equalized=True)[0])
back = G.real_if_to_iq(G.iq_to_real_if(x))
# The broken version has no inverse; the best you can do is low-pass and decimate,
# which returns Re{x} only (the imaginary part, i.e. the sign of frequency, is gone).
back_broken = resample_poly(2 * G.iq_to_real_if(x, shift=False), 1, 2)
interior = slice(40, -40)  # skip the interpolation filters' start-up transients
err = np.abs(back - x)[interior].max() / np.abs(x).max()
err_broken = np.abs(back_broken - x)[interior].max() / np.abs(x).max()
print(f"  round-trip max error (interior): correct {err:.2%}, broken {err_broken:.0%}")

n = np.arange(len(x))
fig, axes = plt.subplots(2, 2, figsize=(11, 4.8), sharex=True)
for col, (rec, name, color, e) in enumerate([(back, "correct conversion", G.BLUE, err),
                                             (back_broken, "broken (no shift)", G.ORANGE, err_broken)]):
    axes[0, col].plot(n, x.imag, color=G.TEXT2, lw=2.5, alpha=0.4, label="original Q")
    axes[0, col].plot(n, rec.imag, color=color, lw=1, label="recovered Q")
    axes[0, col].set(title=f"{name}: Q channel after I/Q → real IF → I/Q", ylabel="Q")
    axes[0, col].legend(loc="upper right", fontsize=8, ncol=2)
    axes[1, col].plot(n, np.abs(rec - x), color=color, lw=1)
    axes[1, col].set(title=f"|error|, max in the interior = {e:.1%} of peak", ylabel="|error|",
                     xlabel="sample n", ylim=(0, 3))
fig.tight_layout()
G.save(fig, "04_roundtrip.png")

# --------------------------------------------------------------------------- #
# Figure 3: filter banks on I/Q and on real IF
# --------------------------------------------------------------------------- #
centres_iq = np.arange(-12.5e6, 12.5e6 + 1, 0.25e6)
centres_if_full = np.arange(-25e6, 25e6 + 1, 0.5e6)
centres_if = np.arange(0, 25e6 + 1, 0.25e6)

R_iq = G.apply_bank(toy, G.gabor_bank(fs, centres_iq, sigma_t))
R_if_full = G.apply_bank(real_if, G.gabor_bank(fs_if, centres_if_full, sigma_t))
R_if_even = G.apply_bank(real_if, G.gabor_bank(fs_if, centres_if, sigma_t, kind="even"))

fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
G.tf_image(axes[0], R_iq, centres_iq, "complex bank on I/Q (25 Msps)")
G.tf_image(axes[1], R_if_full, centres_if_full, "complex bank on real IF (50 Msps), ±25 MHz")
axes[1].axhline(0, color=G.ORANGE, lw=0.8, ls="--")
axes[1].text(30, 1, "mirror below, band above", color=G.TEXT, fontsize=8)
im = G.tf_image(axes[2], R_if_even, centres_if, "even (real) bank on real IF, 0 to 25 MHz")
for ax in axes[1:]:
    ax.set_xlabel("sample n (at 50 Msps)")
fig.colorbar(im, ax=axes, label="dB", shrink=0.9)
fig.suptitle("The I/Q picture reappears in the real IF signal, shifted up by 12.5 MHz",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
G.save(fig, "04_gabor_on_real_if.png")

# --------------------------------------------------------------------------- #
# Figure 4: complex Gabor on real IF = (1/2) complex Gabor on I/Q
# --------------------------------------------------------------------------- #
R_if_pos = G.apply_bank(real_if, G.gabor_bank(fs_if, centres_iq + f_if, sigma_t))
mag_if = 2 * np.abs(R_if_pos[:, ::2])  # factor 2: the real part keeps half the amplitude; ::2 back to 25 Msps
mag_iq = np.abs(R_iq)
inner = slice(60, -60)
rel = np.abs(mag_if - mag_iq)[:, inner].max(axis=1) / mag_iq.max()
print(f"  |complex Gabor on real IF| x 2 vs |complex Gabor on I/Q|: worst-filter error {rel.max():.2%}, "
      f"median {np.median(rel):.3%}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), width_ratios=[1.4, 1])
k = np.argmin(np.abs(centres_iq - 3e6))
nn = np.arange(R_iq.shape[1])
axes[0].plot(nn, mag_iq[k], color=G.TEXT2, lw=3, alpha=0.4, label="on I/Q, f₀ = 3 MHz")
axes[0].plot(nn, mag_if[k], color=G.BLUE, lw=1.2, label="on real IF, f₀ = 15.5 MHz (× 2)")
axes[0].set(title="one filter: the magnitudes lie on top of each other", xlabel="sample n (25 Msps)",
            ylabel="|response|", ylim=(0, 1.0))
axes[0].legend(loc="lower right", fontsize=8)
axes[1].plot(centres_iq * MHz, 100 * rel, color=G.BLUE, marker="o", ms=3)
axes[1].set(title="max difference per filter (% of peak)", xlabel="I/Q filter centre (MHz)", ylabel="%")
fig.tight_layout()
G.save(fig, "04_response_match.png")

# --------------------------------------------------------------------------- #
# Figure 5: real (even/odd) vs complex Gabor filters on a real IF tone
# --------------------------------------------------------------------------- #
N = 2000
nn = np.arange(N)
tone_iq = np.exp(1j * 2 * np.pi * -10e6 * nn / fs)  # I/Q tone at -10 MHz -> real IF tone at 2.5 MHz
tone_if = G.iq_to_real_if(tone_iq)
f0 = f_if - 10e6  # 2.5 MHz: 20 samples per cycle, so the ripple is easy to see
ys = {kind: G.gabor_response(tone_if, G.gabor_atom(fs_if, f0, sigma_t, kind=kind)[1])
      for kind in ["even", "odd", "complex"]}
zoom = slice(1000, 1100)
nz = np.arange(len(tone_if))[zoom]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
axes[0].plot(nz, tone_if[zoom], color=G.TEXT2, lw=1)
axes[0].set(title="input: real IF tone at 2.5 MHz", xlabel="sample n (50 Msps)", ylabel="r[n]")
axes[1].plot(nz, np.abs(ys["even"][zoom]), color=G.ORANGE, label="|even response|")
axes[1].plot(nz, np.abs(ys["odd"][zoom]), color=G.AQUA, label="|odd response|")
axes[1].plot(nz, np.abs(ys["complex"][zoom]) * 2, color=G.BLUE, lw=2, label="|complex response| × 2")
axes[1].set(title="a real filter's magnitude ripples at 2f₀ = 5 MHz; the complex one is flat",
            xlabel="sample n (50 Msps)", ylim=(0, 1.15))
axes[1].legend(loc="upper left", bbox_to_anchor=(0, -0.18), fontsize=8, ncol=3)
fig.tight_layout()
G.save(fig, "04_real_vs_complex_ripple.png")
print("  even^2 + odd^2 == (2|complex|)^2 ?",
      np.allclose(ys["even"][100:-100] ** 2 + ys["odd"][100:-100] ** 2,
                  (2 * np.abs(ys["complex"][100:-100])) ** 2, rtol=1e-3))

# --------------------------------------------------------------------------- #
# Figure 6: mirror leakage into a complex Gabor filter, measured
# --------------------------------------------------------------------------- #
# Feed a unit I/Q tone at f, convert to real IF, filter with a complex Gabor at
# f + 12.5 MHz. Whatever leaks in from the mirror (at -(f + 12.5) MHz) beats
# against the wanted term and makes |response| ripple. The ripple depth
# (max - min) / (max + min) is the leakage ratio.
N = 4000
nn = np.arange(N)
f_grid = np.arange(-12.0e6, 12.01e6, 0.25e6)
fig, ax = plt.subplots(figsize=(10, 3.8))
for st, color in zip([0.1e-6, 0.5e-6, 2.0e-6], [G.ORANGE, G.BLUE, G.AQUA]):
    _, g = G.gabor_atom(fs_if, 0, st)  # baseband envelope; modulate per frequency below
    leak = []
    for f in f_grid:
        r = G.iq_to_real_if(np.exp(1j * 2 * np.pi * f * nn / fs))
        _, gk = G.gabor_atom(fs_if, f + f_if, st)
        m = np.abs(G.gabor_response(r, gk))[1000:-1000]
        leak.append((m.max() - m.min()) / (m.max() + m.min()))
    leak_db = 20 * np.log10(np.maximum(np.array(leak), 1e-6))
    ax.plot((f_grid + f_if) * MHz, leak_db, color=color, marker="o", ms=3,
            label=f"σ = {st*1e6:g} µs (σf = {G.filter_sigma_f(st)*MHz:.2f} MHz)")
ax.axvspan(f_if * MHz - 8.3, f_if * MHz + 8.3, color=G.GRID, zorder=0)
ax.text(f_if * MHz, -15, "802.11a occupied band\n(±8.3 MHz around 12.5)", ha="center", fontsize=8, color=G.TEXT)
ax.set(xlabel="complex filter centre on the real IF signal (MHz)", ylabel="mirror leakage (dB)",
       xlim=(0, 25), ylim=(-128, 5),
       title="Mirror leakage is negligible except near DC and fs'/2, where the band meets its mirror")
ax.axhline(-118, color=G.TEXT2, lw=0.6, ls=":")
ax.text(12.5, -123, "measurement floor", ha="center", fontsize=7, color=G.TEXT2)
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.15), fontsize=8, ncol=3)
G.save(fig, "04_mirror_leakage.png")

# --------------------------------------------------------------------------- #
# Figure 7: a WiSig preamble as I/Q, real IF, and broken real IF
# --------------------------------------------------------------------------- #
x_if = G.iq_to_real_if(x)
x_broken = G.iq_to_real_if(x, shift=False)
fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
G.tf_image(axes[0], G.apply_bank(x, G.gabor_bank(fs, centres_iq, sigma_t)), centres_iq,
           "I/Q, complex bank", floor=-40)
G.tf_image(axes[1], G.apply_bank(x_if, G.gabor_bank(fs_if, centres_if, sigma_t)), centres_if,
           "real IF, complex bank", floor=-40)
G.tf_image(axes[2], G.apply_bank(x_if, G.gabor_bank(fs_if, centres_if, sigma_t, kind="even")), centres_if,
           "real IF, even (real) bank", floor=-40)
im = G.tf_image(axes[3], G.apply_bank(x_broken, G.gabor_bank(fs_if, centres_if, sigma_t)), centres_if,
                "broken (no shift), complex bank", floor=-40)
for ax in axes[1:]:
    ax.set_xlabel("sample n (50 Msps)")
    ax.set_ylabel("")
fig.colorbar(im, ax=axes, label="dB", shrink=0.9)
fig.suptitle("One WiSig 802.11a preamble: the real IF view is the I/Q view moved up 12.5 MHz; the broken one folds it at 0 Hz",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
G.save(fig, "04_wisig_real_if.png")
