# Chapter 4: Gabor filters on a real IF signal

> Script: `python scripts/04_real_if.py` → `figures/04_*.png`

The questions for this chapter:

- If I/Q is converted to a real signal, is information lost?
- Do the mirror image frequencies overlap the signal?
- Should the Gabor filters applied to that real signal be real or complex?

Short answers: **no information is lost** if the conversion is done correctly. **The mirror image only touches the signal at DC and at $f_s'/2$**, and a complex Gabor filter rejects it everywhere else by a margin you can calculate. **Use complex filters** (or even/odd pairs): real filters work, but their magnitudes ripple.

## 4.1 Complex-to-real conversion

Starting from I/Q $x[n]$ at $f_s = 25$ Msps:

1. **Upsample by 2** to $f_s' = 50$ Msps (polyphase interpolation with a low-pass filter): $u[n]$.
2. **Shift up by $f_s'/4 = 12.5$ MHz**: multiply by $e^{j\pi n/2} = 1, j, -1, -j, \dots$ (no trigonometry needed).
3. **Keep the real part**: $r[n] = \mathrm{Re}\{u[n]\,e^{j\pi n/2}\}$.

Writing $z[n] = u[n]e^{j\pi n/2}$, the real part is $r = \tfrac12(z + z^*)$, so the spectrum is

$$R(f) = \tfrac12\,U(f - f_s'/4) \;+\; \tfrac12\,U^*(-f - f_s'/4).$$

The first term is the **band**: the I/Q spectrum moved to be centred at +12.5 MHz, so it occupies 0 to 25 MHz. The second term is its **mirror**: conjugated, flipped and centred at −12.5 MHz, occupying −25 to 0 MHz. **They meet only at 0 Hz and ±25 MHz.** If the I/Q signal has a little guard band at its edges (802.11a uses ±8.3 of the available ±12.5 MHz), they don't touch at all.

![Spectra](../figures/04_spectra.png)

- **Top:** the toy I/Q signal from Chapter 3, with an asymmetric spectrum.
- **Middle:** the real IF signal. The +3 MHz tone now sits at 15.5 MHz, and its mirror at −15.5 MHz. Band and mirror are cleanly separated.
- **Bottom:** the **broken** version, which skips step 2 and takes the real part of the upsampled I/Q directly. The mirror lands *on top of* the band, so +3 MHz and −3 MHz become indistinguishable. This is the overlap you were worried about, and the $f_s'/4$ shift is what prevents it.

## 4.2 Is information lost? Round trip

The conversion can be undone: shift down by $f_s'/4$, low-pass, decimate by 2, and multiply by 2 (the real part kept half the amplitude). `gabor.real_if_to_iq()` does this.

![Round trip](../figures/04_roundtrip.png)

On a real WiSig packet, I/Q → real IF → I/Q recovers the signal to **0.2% of peak** in the interior. The errors at the first and last ~20 samples are start-up transients of the interpolation filters, not lost information. The broken conversion can't be undone: the best recovery returns only the real part (the "recovered Q" is identically zero), with an 85% error. Once the mirror folds onto the band, the sign of frequency is gone.

So the real IF signal holds the same information as the I/Q signal. It uses twice as many samples, each with half the numbers.

## 4.3 Gabor filter banks on the real IF signal

![Gabor banks on real IF](../figures/04_gabor_on_real_if.png)

- **Left:** a complex bank on the I/Q signal (Chapter 3).
- **Middle:** a complex bank on the real IF signal, covering ±25 MHz. The band (top half) is the I/Q picture moved up 12.5 MHz, and the bottom half is its mirror. **The bottom half is redundant**, so a complex bank on a real signal only needs centres from 0 to $f_s'/2$.
- **Right:** an even (real) bank on the real IF signal, 0–25 MHz. Every feature is in the right place, but each one is broken into vertical stripes. That is the ripple explained in §4.5.

### A complex Gabor filter on real IF matches one on I/Q

A complex filter at $f_0 + 12.5$ MHz on the real IF signal sees only the band term, $\tfrac12 U$. Its response should therefore equal **half** the response of a filter at $f_0$ on the I/Q signal, apart from the time base, which is 50 Msps instead of 25 Msps. The script checks this with the same σ in seconds:

![Response match](../figures/04_response_match.png)

The median difference across filters is **0.05% of peak**. It rises to about 4% only for filters at the very edge of the I/Q band (within ~2 MHz of ±12.5 MHz). There the upsampling filter in step 1 is already rolling off, so the cause is the interpolation, not the Gabor filter.

## 4.4 Does the mirror leak into a complex filter?

A complex Gabor filter has a single Gaussian passband, but Gaussians have tails. A filter at $f_0$ (on the real IF signal) picks up the mirror image, which sits at $-f_0$, a distance $2f_0$ away, with gain

$$L(f_0) = \exp\!\left(-\frac{(2f_0)^2}{2\sigma_f^2}\right) = \exp\!\left(-\frac{2 f_0^2}{\sigma_f^2}\right),$$

and the same holds near the top edge with $f_0$ replaced by $f_s'/2 - f_0$, because the mirror also wraps around at Nyquist. The script measures the leakage directly: it feeds a tone, filters it, and measures how much the response magnitude ripples as the band and mirror terms beat against each other.

![Mirror leakage](../figures/04_mirror_leakage.png)

- **Leakage only matters within a few $\sigma_f$ of DC and of $f_s'/2$.** These are exactly where the band and mirror meet.
- **Short filters leak more**, because they are wide in frequency. With $\sigma = 0.1\ \mu s$ ($\sigma_f = 1.6$ MHz) a filter needs to be ~3.5 MHz from the edges to get below −80 dB. With $\sigma = 0.5\ \mu s$, ~1 MHz is enough.
- **The formula matches the measurement.** For $\sigma = 0.5\ \mu s$ at 0.5 MHz from DC it predicts −43 dB, and the script measures −43 dB.
- **Rule of thumb:** keep every filter centre at least **$1.5\,\sigma_f$** from DC and from $f_s'/2$ for −40 dB leakage, or **$2.2\,\sigma_f$** for −80 dB.
- **Below about −90 dB** the curves flatten out. That floor comes from the measurement and from the interpolation filter's stopband. So does the small bump near 12.5 MHz, a trace of the interpolation image that sits exactly at the band centre when the I/Q tone is near 0 Hz. Neither is Gabor leakage.
- **For 802.11a** (the grey band, 4.2–20.8 MHz on the real IF axis), all three σ values keep the leakage below about −65 dB, and the worst point (−68 dB) is the interpolation residue at band centre, not the Gabor filter.

## 4.5 Real or complex Gabor filters on the real IF signal?

A real signal has a symmetric spectrum, so the objection from Chapter 3 no longer applies: a real filter's second passband at $-f_0$ sees only the mirror, which is a copy of the band. Real filters therefore *work* on real IF. The difference shows up in what their output means.

![Ripple](../figures/04_real_vs_complex_ripple.png)

- Feed a steady tone at $f_0$ and the **even** filter's response is $\cos(2\pi f_0 n/f_s' + \phi)$. Its magnitude swings between 0 and 1 at **$2f_0$**, so it is not an envelope. The **odd** filter ripples the same way, a quarter cycle shifted.
- The **complex** filter's magnitude is flat. The script also confirms $\text{even}^2 + \text{odd}^2 = (2\,|\text{complex}|)^2$: the complex filter *is* the even/odd pair.

**Is information lost by using real filters?** Not in principle. Each even-filter output is the real part of a narrow-band signal with a one-sided spectrum, and such a signal can be rebuilt from its real part (that's what a Hilbert transform does). In practice, though:

1. A single real response sample doesn't tell you the local amplitude. You need neighbouring samples, or the odd partner.
2. You need twice as many real numbers to say what one complex coefficient says. If you subsample the response (a hop > 1, as in a Gabor transform), the real-only version breaks first.
3. Magnitude features built from real filters inherit the $2f_0$ ripple, which shows up as the striping in the even-bank figures.

**Recommendation:** on a real IF signal, use **complex Gabor filters**, equivalently **even/odd pairs as two real channels**. Place their centres between $\sim1.5\sigma_f$ and $f_s'/2 - 1.5\sigma_f$, and drop the negative-frequency half of the bank because it only duplicates the mirror.

## 4.6 A real packet

![WiSig as I/Q and real IF](../figures/04_wisig_real_if.png)

One equalized WiSig preamble, shown four ways:

1. I/Q with a complex bank.
2. Real IF with a complex bank: the same picture, moved up 12.5 MHz.
3. Real IF with an even (real) bank: the right content, overlaid with $2f_0$ striping.
4. The broken conversion: the STF comb is folded at 0 Hz and the ±k subcarrier pairs land on top of each other.

## Summary

| | I/Q (complex, $f_s$) | Real IF (real, $2f_s$) |
|---|---|---|
| Information | everything | everything (round trip 0.2%) |
| Complex Gabor filter | one passband; distinguishes ±f | sees band only; equals ½ × the I/Q response |
| Real Gabor filter | **adds** +f and −f together: wrong for I/Q | works, but its magnitude ripples at $2f_0$ |
| Filter centres needed | $-f_s/2 \dots +f_s/2$ | $0 \dots f_s'/2$, kept ~1.5–2 $\sigma_f$ from each edge |
| Mirror-image risk | none | only near DC and $f_s'/2$; exact formula in §4.4 |
| Main failure mode | using real filters | skipping the $f_s'/4$ shift |
