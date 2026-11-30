# Chapter 3: 1D Gabor filters on I/Q data

> Script: `python scripts/03_gabor_1d_iq.py` → `figures/03_*.png`
>
> Every example uses **25 Msps**, the WiSig sample rate, and the same envelope, $\sigma = 0.5\ \mu s$ (12.5 samples), unless stated otherwise.

This chapter answers three questions:

1. **What comes out of a Gabor filter?** A sequence, not a number. A single number comes from a different but related operation.
2. **Real or complex, for I/Q?** Complex, and for I/Q it's close to mandatory.
3. **How do clean simulated preambles compare with real captured ones?**

## 3.1 The 1D Gabor filter

Sample a Gabor atom at rate $f_s$ and use it as a convolution kernel:

$$g[n] = \frac{1}{A}\exp\!\left(-\frac{(n/f_s)^2}{2\sigma^2}\right) e^{\,j2\pi f_0 n / f_s}, \qquad |n| \le 4\sigma f_s$$

Because the Fourier transform of a Gaussian is a Gaussian, its frequency response is a Gaussian bump centred at $f_0$:

$$|H(f)| = \exp\!\left(-\frac{(f-f_0)^2}{2\sigma_f^2}\right), \qquad \sigma_f = \frac{1}{2\pi\sigma}$$

With $\sigma = 0.5\ \mu s$ this gives $\sigma_f = 0.32$ MHz. Here $\sigma$ is the width of the *amplitude* envelope, the parameter used in code. The energy RMS widths from Chapter 1 are $\sigma/\sqrt2$ and $\sigma_f/\sqrt2$.

**Normalisation.** The code chooses $A$ so that a unit-amplitude complex tone at $f_0$ produces a response magnitude of exactly 1 ("peak" normalisation). Magnitudes then read directly as amplitudes. The textbook alternative is unit energy, $\|g\| = 1$, which preserves energy across a transform. If you later use Gabor outputs as regression targets, pick one deliberately, because they differ by a frequency-independent constant.

There are three kinds:

![1D Gabor filters](../figures/03_kernels_1d.png)

| Kind | Taps | Passbands |
|---|---|---|
| complex | $g[n]$ | **one**, at $+f_0$ |
| even (real) | $\mathrm{Re}\,g[n]$, cosine | two, at $\pm f_0$ |
| odd (real) | $\mathrm{Im}\,g[n]$, sine | two, at $\pm f_0$ |

A real kernel always has a spectrum that is symmetric about 0 Hz, so it can't avoid having a passband at $-f_0$ as well. This matters a great deal for I/Q, because I/Q spectra are *not* symmetric.

## 3.2 What comes out

Apply the filter by convolution:

$$y[n] = (x * g)[n] = \sum_m x[m]\, g[n-m]$$

The output $y[n]$, the **Gabor response**, is **another complex sequence with one value per input sample**. It is not a single number. The figure feeds two tone bursts through one complex Gabor filter centred at $f_0 = 4$ MHz.

![What comes out of one complex Gabor filter](../figures/03_what_comes_out.png)

Reading it row by row:

- **The response oscillates.** It is *not* shifted to baseband. A Gabor filter is a band-pass filter, and what passes keeps its own frequency.
- **The magnitude $|y[n]|$ is the slow part.** It is the envelope of whatever energy sits near $f_0$. For the 4.0 MHz tone it is 1.00. For the 4.4 MHz tone it is 0.454, exactly the Gaussian prediction $e^{-(0.4)^2/(2\cdot0.318^2)}$. Where the burst starts and stops, the magnitude ramps over about $\pm2\sigma$, which is the filter's time resolution.
- **The phase rotates at the *input* frequency.** The script fits it and gets 4.00 MHz and 4.40 MHz. The bottom row removes an $f_0$ ramp: the phase is flat for the matched tone and slopes at 0.4 MHz for the offset tone. The magnitude says *how much* energy is near $f_0$, and the phase says *exactly where* it is.

## 3.3 Coefficient, response, transform

Your instinct that "a Gabor filter gives one number" describes something real. It's a different operation:

- A **Gabor coefficient** is the inner product of the signal with *one* atom placed at time $t_0$ and frequency $f_0$:
  $$c(t_0, f_0) = \frac{1}{A}\sum_m x[m]\, e^{-\frac{(m/f_s - t_0)^2}{2\sigma^2}}\, e^{-j2\pi f_0 (m/f_s - t_0)}$$
  It is a single complex number.
- With the kernel defined above, that coefficient is **exactly one sample of the response**: $c(t_0, f_0) = y_{f_0}[t_0 f_s]$. The script computes both and gets $0.4938 + 0.0020j$ for each.
- A **Gabor filter bank** is many filters at different $f_0$, which gives one response per filter: a $K \times N$ array.
- The **Gabor transform** is that array sampled on a time grid (every $H$ samples): a $K \times (N/H)$ grid of complex coefficients.

![Coefficient, response, transform](../figures/03_coefficient_response_transform.png)

The toy signal has a +3 MHz tone (always on), a chirp from −10 to +10 MHz (samples 100–500) and a BPSK burst at −6 MHz (samples 600–950). Left: the response of the 3 MHz filter. The dip near sample 350 is the chirp sweeping through 3 MHz and interfering with the tone. Middle: all 101 responses stacked, which forms an image. Right: keeping every 16th column gives the Gabor transform.

**Redundancy.** That grid holds 101 × 64 = 6,464 complex coefficients for 1,024 complex input samples, about 6× oversampled. Gabor's critical tiling ($\Delta t\,\Delta f = 1$) would hold exactly 1,024, but it is numerically fragile. Practical transforms oversample.

**Relation to the STFT.** An STFT with a Gaussian window computes $\sum_m x[m]\,w[m-n_0]\,e^{-j2\pi f_0 m/f_s}$. That equals our coefficient times $e^{-j2\pi f_0 n_0/f_s}$: the magnitudes are identical, and the phases differ by a known ramp. When comparing phases across libraries, check which convention each uses.

## 3.4 Real or complex, for I/Q?

**Complex.** An I/Q signal can hold different content at $+f$ and $-f$. A real Gabor filter has passbands at both, so it adds them together.

![Real vs complex on I/Q](../figures/03_real_vs_complex_on_iq.png)

- A complex filter at +4 MHz gives a mean |response| of 1.00 to a +4 MHz tone and 0.00 to a −4 MHz tone. It can tell them apart.
- An even (real) filter at +4 MHz gives 1.00 to *both*. It can't.
- Applied as a bank to the toy signal, the real filters mirror every feature: the tone appears at ±3 MHz, the BPSK burst at ±6 MHz and the chirp as an X.

So for I/Q data, complex Gabor filters are the norm. Real ones only make sense on a real-valued signal, which is the subject of [Chapter 4](04_real_if.md).

## 3.5 Choosing σ: the time/frequency trade-off

![Trade-off](../figures/03_tradeoff.png)

- $\sigma = 0.1\ \mu s$ ($\sigma_f = 1.6$ MHz): sharp in time, so the BPSK symbol transitions and the chirp's onset are crisp, but the tone is smeared over ±4 MHz.
- $\sigma = 2\ \mu s$ ($\sigma_f = 0.08$ MHz): the tone is a thin line, but the chirp is a blur and the BPSK burst barely resolves in time.
- $\sigma = 0.5\ \mu s$ is the compromise used here. It is narrow enough in frequency to separate the 802.11a short-training tones, which are 1.25 MHz apart.

A constant-bandwidth (linear) bank like this one is the natural choice for I/Q. The spectrum is flat from $-f_s/2$ to $+f_s/2$, and a log-spaced (constant-Q, wavelet-style) bank has no sensible meaning across zero frequency.

## 3.6 Simulated vs real: TorchSig vs WiSig

### The data

- **WiSig** (Hanna, Karunaratne & Cabric, 2022): 802.11a/g transmissions from commercial WiFi cards, captured by software-defined radios at **25 Msps**. Each example is the **first 256 samples** of a packet (10.24 µs), which covers the short training field (STF) and the start of the long training field (LTF). Each example comes in two versions: *raw*, and *equalized* (channel-equalized using the LTF, with the CFO estimated and then *re-applied*, so the CFO is still present). This tutorial uses the SingleDay subset: 28 transmitters × 10 receivers × 800 packets.
- **TorchSig** 2.2 builds structured 802.11a frames (STF → LTF → SIGNAL → DATA) at 80 Msps. Its dataset API caps signal bandwidth at $f_s/2$, so it can't produce a 20 MHz channel at 25 Msps directly. `gabor.torchsig_80211a()` calls its frame builder and resamples 80 → 25 Msps. No impairments or noise are added: the TorchSig signal is clean apart from resampling.
- Every example is scaled to unit average power.

The STF consists of 12 subcarriers spaced 4 × 312.5 kHz = **1.25 MHz** apart (±1.25, ±2.5 … ±7.5 MHz), with no DC subcarrier. It repeats every 0.8 µs and lasts 8 µs, which is **200 samples** at 25 Msps.

![Sim vs real](../figures/03_sim_vs_real.png)

What the same complex Gabor filter bank shows:

- **All three share the STF fingerprint.** Horizontal lines every 1.25 MHz for the first 200 samples, then a broadband change where the LTF begins. The equalized WiSig packet lines up with the TorchSig frame almost sample for sample. The raw packet is offset slightly in time.
- **The DC null is missing in real data.** The STF has no DC subcarrier, and TorchSig's 0 Hz filter sits 55 dB below the STF lines. Raw WiSig has a strong 0 Hz line: for this transmitter/receiver pair it is only 1.4 dB below the STF lines. That is the signature of receiver DC offset or LO leakage, and it is **receiver-dependent**: across four pairs checked it ranged from +17 dB to −22 dB relative to the STF lines. Equalization lowers it to between −12 and −21 dB, still far above the simulation.
- **Out-of-band content.** Raw WiSig has energy near −11 MHz that belongs to no WiFi subcarrier: a spur, or adjacent-channel energy, captured by the receiver. It is also receiver-dependent (from −17 dB down to −45 dB relative to the STF lines for three of the pairs, and above the STF lines for the fourth). Equalization brings it down to about −45 dB.

![One filter over time](../figures/03_one_filter_sim_vs_real.png)

The 3.75 MHz filter sits on STF subcarrier +12. Its magnitude is steady through the STF in all three sources and drops when the LTF starts. Two differences between real and simulated data are visible:

- The equalized data has a consistent dip around sample 75 that also shows up in the 200-packet average, so it is systematic and not noise. It isn't in the raw data, which suggests it comes from the equalization processing. Its exact cause isn't known.
- After sample 200 the equalized curve departs from the other two. This is consistent with the equalized packets having slightly different timing near the STF/LTF boundary.

![Band energy](../figures/03_band_energy.png)

Average energy per filter over 200 TorchSig frames and 560 WiSig packets (7 transmitters × 4 receivers × 20 packets). All three show the STF comb, and the agreement inside the band is within a few dB. The real data differs at the edges: raw WiSig shows the −11 MHz spur, and equalized WiSig has the lowest out-of-band floor. (This average covers all 256 samples, including the LTF's broadband onset, so it fills in the DC null for every source. Use the STF-only numbers above to compare DC.)

### What the magnitudes *don't* show: CFO

WiSig packets carry a carrier frequency offset. Estimated from the STF's 0.8 µs periodicity, the script finds about **−18 kHz**, consistent across packets from this transmitter/receiver pair (spread under 1 kHz). That is 1/18 of $\sigma_f$, so it is invisible in any magnitude plot. It is fully present in the **phase** of every Gabor response, which over the 8 µs STF rotates by $2\pi \times 18\,\text{kHz} \times 8\ \mu s \approx 0.9$ rad relative to the clean simulation. Magnitude features are blind to CFO; phase features are dominated by it.

## 3.7 Back to the loss-function question

With the output understood, the question deferred from planning can be stated precisely. "Predict the Gabor filter bank output and compare it to the true output" could mean any of these targets, given a fixed complex filter bank:

| Target | Shape | Sensitive to | Notes |
|---|---|---|---|
| Full complex Gabor transform | $K \times T$ complex | everything, including CFO, timing and carrier phase | Regress real and imaginary parts. Phase convention (§3.3) must be fixed. |
| Gabor energy, $\lvert c\rvert$ or $\log\lvert c\rvert^2$ | $K \times T$ real | spectral and temporal structure | Ignores CFO and carrier phase, like the vision features in Chapter 2. |
| Magnitude + phase-difference terms | $K \times T$ real, plus phase differences | structure plus *relative* phase | Phase differences across time remove the absolute carrier phase but keep the CFO. |
| Band energy (time-averaged) | $K$ real | spectrum only | What the band-energy figure shows. Throws away time. |

Questions to settle next:

1. What does the model *see* and what does it *predict*: the same signal (a reconstruction loss), a cleaned version, or a different signal?
2. Should the loss care about CFO and absolute phase? For RF fingerprinting (what WiSig was built for), CFO is a *feature*. For modulation recognition it's a nuisance.
3. Which σ, how many filters, and what hop? The trade-off in §3.5 decides what structure the loss can "see."
4. Should the loss be computed on I/Q, or on a real IF signal ([Chapter 4](04_real_if.md))?

## References

- S. Hanna, S. Karunaratne, D. Cabric, "WiSig: A Large-Scale WiFi Signal Dataset for Receiver and Channel Agnostic RF Fingerprinting," *IEEE Access* 10, 22808–22818 (2022). doi:10.1109/ACCESS.2022.3154790. Data CC BY-NC-SA 4.0.
- TorchSig 2.2.0, TorchDSP, MIT licence. github.com/TorchDSP/torchsig
- IEEE Std 802.11, Clause 17 (OFDM PHY): STF and LTF definitions.
