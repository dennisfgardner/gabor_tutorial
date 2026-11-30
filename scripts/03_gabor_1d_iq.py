"""Chapter 3: 1D Gabor filters on I/Q data.

Figures:
    03_kernels_1d.png             complex, even and odd filters and their frequency responses
    03_what_comes_out.png         a tone through one complex Gabor filter: the response is a sequence
    03_coefficient_response_transform.png  one coefficient, one response, the whole transform
    03_real_vs_complex_on_iq.png  a real Gabor filter can't tell +f0 from -f0 on I/Q
    03_tradeoff.png               the envelope width trades time resolution for frequency resolution
    03_sim_vs_real.png            TorchSig vs WiSig equalized vs WiSig raw: Gabor transforms
    03_one_filter_sim_vs_real.png one filter's response over time on the three datasets
    03_band_energy.png            average energy per filter across many packets
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

import gabor as G

G.setup_style()
print("Chapter 3")

fs = 25e6  # same sample rate as WiSig, used for every example in this chapter
us = 1e6  # seconds -> microseconds for axes
MHz = 1e-6  # Hz -> MHz for axes

sigma_t = 0.5e-6  # envelope sigma: 0.5 us = 12.5 samples
sigma_f = G.filter_sigma_f(sigma_t)  # width of |H(f)|: ~0.32 MHz
print(f"  envelope sigma_t = {sigma_t*us:.2f} us ({sigma_t*fs:.1f} samples), filter sigma_f = {sigma_f*MHz:.3f} MHz")

# --------------------------------------------------------------------------- #
# Figure 1: the three kinds of 1D Gabor filter
# --------------------------------------------------------------------------- #
f0 = 4e6
fig, axes = plt.subplots(2, 3, figsize=(11, 4.8), sharex="row", sharey="row")
for col, kind in enumerate(["complex", "even", "odd"]):
    t, g = G.gabor_atom(fs, f0, sigma_t, kind=kind)
    ax = axes[0, col]
    if kind == "complex":
        ax.plot(t * us, g.real, color=G.BLUE, marker=".", ms=3, label="real")
        ax.plot(t * us, g.imag, color=G.ORANGE, marker=".", ms=3, label="imag")
        ax.legend(loc="upper right", fontsize=8)
    else:
        ax.plot(t * us, g, color=G.BLUE, marker=".", ms=3)
    ax.set(title=f"{kind} Gabor filter taps", xlabel="time (µs)")
    f, H = G.frequency_response(g, fs)
    axes[1, col].plot(f * MHz, np.abs(H), color=G.BLUE)
    axes[1, col].set(title=f"{kind}: |H(f)|", xlabel="frequency (MHz)", xlim=(-12.5, 12.5))
    for ff in (-f0, f0):
        axes[1, col].axvline(ff * MHz, color=G.TEXT2, lw=0.6, ls=":")
axes[0, 0].set_ylabel("tap value")
axes[1, 0].set_ylabel("gain")
axes[1, 0].annotate("one passband, at +f₀", (f0 * MHz, 1), xytext=(-110, -10), textcoords="offset points",
                    color=G.TEXT, fontsize=8)
axes[1, 1].annotate("two passbands, ±f₀", (f0 * MHz, 0.98), xytext=(-110, -10), textcoords="offset points",
                    color=G.TEXT, fontsize=8)
fig.suptitle(f"1D Gabor filters, f₀ = {f0*MHz:g} MHz, σ = {sigma_t*us:g} µs, at 25 Msps", x=0.01, ha="left",
             fontsize=10, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
G.save(fig, "03_kernels_1d.png")

# --------------------------------------------------------------------------- #
# Figure 2: what comes out of one complex Gabor filter
# --------------------------------------------------------------------------- #
N = 1000
n = np.arange(N)
t = n / fs
burst = (n >= 300) & (n < 700)
t_g, g = G.gabor_atom(fs, f0, sigma_t, kind="complex")

fig, axes = plt.subplots(4, 2, figsize=(11, 7.5), sharex=True)
for col, f_tone in enumerate([4.0e6, 4.4e6]):
    x = burst * np.exp(1j * 2 * np.pi * f_tone * t)
    y = G.gabor_response(x, g)
    predicted = np.exp(-((f_tone - f0) ** 2) / (2 * sigma_f**2))
    mid = slice(400, 600)
    measured = np.abs(y[mid]).mean()
    phase_slope = np.polyfit(t[mid], np.unwrap(np.angle(y[mid])), 1)[0] / (2 * np.pi)
    print(f"  tone {f_tone*MHz:.1f} MHz: |response| {measured:.3f} (Gaussian predicts {predicted:.3f}); "
          f"phase rotates at {phase_slope*MHz:.3f} MHz")

    zoom = (n >= 250) & (n < 750)
    axes[0, col].plot(n[zoom], x.real[zoom], color=G.BLUE, lw=1)
    axes[0, col].set(title=f"input: complex tone at {f_tone*MHz:.1f} MHz (real part)", ylabel="Re{x}")
    axes[1, col].plot(n[zoom], y.real[zoom], color=G.BLUE, lw=1)
    axes[1, col].plot(n[zoom], y.imag[zoom], color=G.ORANGE, lw=1)
    axes[1, col].set(title="Gabor response (real blue, imag orange)",
                     ylabel="y[n]", ylim=(-1.15, 1.15))
    axes[2, col].plot(n[zoom], np.abs(y[zoom]), color=G.BLUE)
    axes[2, col].axhline(predicted, color=G.TEXT2, lw=0.8, ls="--")
    axes[2, col].set(title=f"|response| ≈ {measured:.2f}: how much energy is near f₀", ylabel="|y[n]|",
                     ylim=(0, 1.15))
    # Remove an f0 carrier so the plot shows only the offset between tone and filter
    rel = np.unwrap(np.angle(y[zoom] * np.exp(-1j * 2 * np.pi * f0 * t[zoom])))
    axes[3, col].plot(n[zoom], rel - rel[len(rel) // 2], color=G.BLUE)
    axes[3, col].set(title=f"phase rotates at {phase_slope*MHz:.2f} MHz (the tone), shown relative to f₀",
                     ylabel="unwrapped phase\nminus f₀ ramp (rad)", xlabel="sample n", ylim=(-30, 30))
fig.suptitle(f"One complex Gabor filter (f₀ = {f0*MHz:g} MHz) applied to two tone bursts", x=0.01, ha="left",
             fontsize=10, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.96))
G.save(fig, "03_what_comes_out.png")

# --------------------------------------------------------------------------- #
# A toy composite signal used by the next few figures
# --------------------------------------------------------------------------- #
N = 1024
n = np.arange(N)
t = n / fs
toy = G.toy_iq(fs, N)  # +3 MHz tone, -10 -> +10 MHz chirp, BPSK burst at -6 MHz

centres = np.arange(-12.5e6, 12.5e6 + 1, 0.25e6)
bank = G.gabor_bank(fs, centres, sigma_t, kind="complex")


tf_image = G.tf_image


# --------------------------------------------------------------------------- #
# Figure 3: coefficient vs response vs transform
# --------------------------------------------------------------------------- #
R = G.apply_bank(toy, bank)
k_sel = np.argmin(np.abs(centres - 3e6))
n0 = 300
coef_direct = G.gabor_coefficient(toy, fs, n0 / fs, centres[k_sel], sigma_t)
print(f"  Gabor coefficient at n0={n0}, f0=3 MHz: direct inner product {coef_direct:.4f}, "
      f"response sample {R[k_sel, n0]:.4f}")

hop = 16
fig = plt.figure(figsize=(13, 4), layout="constrained")
gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.2, 1.2])
ax = fig.add_subplot(gs[0])
ax.plot(n, np.abs(R[k_sel]), color=G.BLUE)
ax.plot([n0], [np.abs(R[k_sel, n0])], "o", ms=8, color=G.ORANGE, mec="white", mew=2)
ax.annotate(f"one Gabor coefficient\n= {R[k_sel, n0]:.2f}", (n0, np.abs(R[k_sel, n0])),
            xytext=(20, -50), textcoords="offset points", fontsize=8, color=G.TEXT,
            arrowprops=dict(arrowstyle="-", color=G.TEXT2, lw=0.6))
ax.set(title="Gabor response of the 3 MHz filter", xlabel="sample n", ylabel="|y[n]|", ylim=(0, 1.0))
ax2 = fig.add_subplot(gs[1])
im = tf_image(ax2, R, centres, f"all {len(centres)} responses, every sample")
ax2.axhline(centres[k_sel] * MHz, color=G.ORANGE, lw=0.8, ls="--")
ax2.plot([n0], [centres[k_sel] * MHz], "o", ms=7, color=G.ORANGE, mec="white", mew=1.5)
ax3 = fig.add_subplot(gs[2])
tf_image(ax3, R[:, ::hop], centres, f"Gabor transform: every {hop}th sample", extent_n=N)
ax3.set_ylabel("")
fig.colorbar(im, ax=[ax2, ax3], label="dB", shrink=0.9)
fig.suptitle("A coefficient is one number; a response is one row; the transform is the grid",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
G.save(fig, "03_coefficient_response_transform.png")

# --------------------------------------------------------------------------- #
# Figure 4: real vs complex Gabor filters on I/Q
# --------------------------------------------------------------------------- #
N4 = 1000
n4 = np.arange(N4)
results = {}
for kind in ["complex", "even"]:
    _, gk = G.gabor_atom(fs, f0, sigma_t, kind=kind)
    for sign in (+1, -1):
        x = np.exp(1j * 2 * np.pi * sign * f0 * n4 / fs)
        results[(kind, sign)] = np.abs(G.gabor_response(x, gk)[300:700]).mean()
print("  mean |response| of a filter at +4 MHz:", {f"{k} vs {'+' if s>0 else '-'}4MHz": round(v, 3)
                                                 for (k, s), v in results.items()})

fig = plt.figure(figsize=(12, 3.8))
gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1.2, 1.2])
ax = fig.add_subplot(gs[0])
xpos = np.arange(2)
w = 0.36
for i, (kind, color) in enumerate([("complex", G.BLUE), ("even", G.ORANGE)]):
    vals = [results[(kind, +1)], results[(kind, -1)]]
    bars = ax.bar(xpos + (i - 0.5) * w, vals, w * 0.92, color=color, label=f"{kind} Gabor filter")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color=G.TEXT)
ax.set_xticks(xpos, ["tone at +4 MHz", "tone at −4 MHz"])
ax.set(title="mean |response| of a filter at +4 MHz", ylim=(0, 1.2))
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=8, ncol=1)
bank_even = G.gabor_bank(fs, centres, sigma_t, kind="even")
tf_image(fig.add_subplot(gs[1]), G.apply_bank(toy, bank), centres, "complex bank on the toy I/Q signal")
tf_image(fig.add_subplot(gs[2]), G.apply_bank(toy, bank_even), centres, "even (real) bank: every feature mirrored")
fig.suptitle("On I/Q, a real Gabor filter answers for +f₀ and −f₀ together; a complex one separates them",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
G.save(fig, "03_real_vs_complex_on_iq.png")

# --------------------------------------------------------------------------- #
# Figure 5: time / frequency trade-off
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, st in zip(axes, [0.1e-6, 0.5e-6, 2.0e-6]):
    b = G.gabor_bank(fs, centres, st, kind="complex")
    tf_image(ax, G.apply_bank(toy, b), centres,
             f"σ = {st*us:g} µs ({st*fs:.1f} samples), filter σf = {G.filter_sigma_f(st)*MHz:.2f} MHz")
for ax in axes[1:]:
    ax.set_ylabel("")
fig.suptitle("Short filters resolve the BPSK symbol edges and the chirp; long filters resolve the tones",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
G.save(fig, "03_tradeoff.png")

# --------------------------------------------------------------------------- #
# Simulated vs real 802.11a preambles
# --------------------------------------------------------------------------- #
wisig = G.load_wisig()
sim = G.unit_power(G.torchsig_80211a(n_signals=200, seed=1))
eq = G.unit_power(G.wisig_iq(wisig, tx=0, rx=0, equalized=True))
raw = G.unit_power(G.wisig_iq(wisig, tx=0, rx=0, equalized=False))
datasets = [("TorchSig, clean", sim), ("WiSig, equalized", eq), ("WiSig, raw", raw)]
n256 = np.arange(256)
stf_end = int(8e-6 * fs)  # STF lasts 8 us = 200 samples at 25 Msps

fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, gridspec_kw=dict(height_ratios=[1, 2]))
for col, (name, X) in enumerate(datasets):
    x = X[0]
    axes[0, col].plot(n256, np.abs(x), color=G.BLUE, lw=1)
    axes[0, col].set(title=name, ylabel="|x[n]|" if col == 0 else "", ylim=(0, 3.5))
    im = tf_image(axes[1, col], G.apply_bank(x, bank), centres, "Gabor transform (dB)", floor=-40)
    if col < 2:
        for ax in axes[:, col]:
            ax.axvline(stf_end, color=G.ORANGE, lw=0.8, ls="--")
        axes[0, col].text(stf_end - 4, 3.1, "STF | LTF", ha="center", fontsize=8, color=G.TEXT)
    if col:
        axes[1, col].set_ylabel("")
fig.colorbar(im, ax=axes[1, :], label="dB", shrink=0.9)
fig.suptitle("The same complex Gabor filter bank on one 802.11a preamble from each source (256 samples = 10.24 µs)",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
G.save(fig, "03_sim_vs_real.png")

# One filter, on an STF tone: subcarrier 12 x 312.5 kHz = 3.75 MHz
f_stf = 3.75e6
_, g_stf = G.gabor_atom(fs, f_stf, sigma_t, kind="complex")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
for (name, X), color in zip(datasets, [G.BLUE, G.ORANGE, G.AQUA]):
    Y = np.abs(np.array([G.gabor_response(x, g_stf) for x in X[:200]]))
    axes[0].plot(n256, Y[0], color=color, label=name)
    axes[1].plot(n256, Y.mean(0), color=color, label=name)
for ax in axes:
    ax.axvline(stf_end, color=G.TEXT2, lw=0.8, ls="--")
    ax.set(xlabel="sample n")
axes[0].set(title="one packet", ylabel="|response|")
axes[1].set(title="average of 200 packets (same transmitter and receiver)")
axes[1].legend(loc="upper right", fontsize=8)
fig.suptitle("The 3.75 MHz filter sits on an STF subcarrier: steady during the STF, then it drops at the LTF",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.92))
G.save(fig, "03_one_filter_sim_vs_real.png")

# Average energy per filter over many packets and transmitter/receiver pairs
def band_energy(X):
    return np.mean([np.mean(np.abs(G.apply_bank(x, bank)) ** 2, axis=1) for x in X], axis=0)


many_eq, many_raw = [], []
for tx in range(0, 28, 4):
    for rx in range(0, 10, 3):
        many_eq.append(G.wisig_iq(wisig, tx, rx, True)[:20])
        many_raw.append(G.wisig_iq(wisig, tx, rx, False)[:20])
many_eq = G.unit_power(np.concatenate(many_eq))
many_raw = G.unit_power(np.concatenate(many_raw))
print(f"  band energy averaged over {len(many_eq)} WiSig packets ({len(range(0,28,4))} tx x {len(range(0,10,3))} rx)")

fig, ax = plt.subplots(figsize=(10, 3.6))
for (name, X), color in zip([("TorchSig, clean", sim), ("WiSig, equalized", many_eq), ("WiSig, raw", many_raw)],
                            [G.BLUE, G.ORANGE, G.AQUA]):
    e = band_energy(X)
    ax.plot(centres * MHz, 10 * np.log10(e / e.max()), color=color, label=name, marker="o", ms=3)
for k in range(-24, 25, 4):
    if k:
        ax.axvline(k * 0.3125, color=G.GRID, lw=0.8, zorder=0)
ax.set(xlabel="filter centre f₀ (MHz)", ylabel="mean |response|² (dB)", ylim=(-45, 2), xlim=(-12.5, 12.5),
       title="Average energy per Gabor filter: STF subcarriers (every 1.25 MHz) dominate all three")
ax.legend(loc="lower center", fontsize=8, ncol=3)
G.save(fig, "03_band_energy.png")

# --------------------------------------------------------------------------- #
# Numbers quoted in the text: DC and the -11 MHz spur during the STF only
# --------------------------------------------------------------------------- #
probe = G.gabor_bank(fs, np.array([0.0, 1.25e6, -11e6]), sigma_t)


def stf_levels(X):
    """Energy at 0 Hz and -11 MHz relative to the 1.25 MHz STF line, STF samples only (dB)."""
    E = np.mean([np.mean(np.abs(G.apply_bank(x, probe)[:, 30:170]) ** 2, axis=1) for x in X], axis=0)
    return 10 * np.log10(E[0] / E[1]), 10 * np.log10(E[2] / E[1])


dc, spur = stf_levels(sim[:100])
print(f"  STF-only levels re 1.25 MHz line: TorchSig  DC {dc:6.1f} dB  -11 MHz {spur:6.1f} dB")
for tx, rx in [(0, 0), (5, 3), (12, 6), (20, 9)]:
    for equalized in (False, True):
        dc, spur = stf_levels(G.unit_power(G.wisig_iq(wisig, tx, rx, equalized)[:100]))
        print(f"  STF-only levels re 1.25 MHz line: WiSig tx{tx:<2} rx{rx} {'eq ' if equalized else 'raw'}"
              f"  DC {dc:6.1f} dB  -11 MHz {spur:6.1f} dB")

# CFO from the STF's 0.8 us periodicity (20 samples at 25 Msps)
lag = 20
for name, X in [("TorchSig", sim), ("WiSig raw", raw), ("WiSig eq", eq)]:
    c = np.sum(X[:, lag:180] * np.conj(X[:, : 180 - lag]), axis=1)
    cfo = np.angle(c) / (2 * np.pi * lag / fs)
    print(f"  CFO estimate {name:9}: median {np.median(cfo)/1e3:7.2f} kHz, spread {np.std(cfo)/1e3:.2f} kHz")
