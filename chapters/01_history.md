# Chapter 1: Dennis Gabor and the elementary signal

> Script: `python scripts/01_history.py` → `figures/01_*.png`

## Who he was

Dennis Gabor (Gábor Dénes) was born in Budapest on 5 June 1900. He trained as an electrical engineer in Berlin, where his doctoral work was on high-speed cathode-ray oscillographs, and then worked at Siemens & Halske. He left Germany in 1933. From 1933 to 1948 he worked in the research laboratory of British Thomson-Houston in Rugby, England, and in 1948 he moved to Imperial College London. He won the 1971 Nobel Prize in Physics "for his invention and development of the holographic method." He conceived holography in 1947 while trying to improve the resolution of the electron microscope. He died in London on 9 February 1979.

Holography made him famous. The idea this tutorial cares about came a year earlier, from his work as a communications engineer.

## The 1946 paper: *Theory of Communication*

In 1946 Gabor published "Theory of communication" in the *Journal of the IEE*. The paper has three parts: the analysis of information, the analysis of hearing, and frequency compression and expansion. The question behind it was practical: telephone and radio channels were scarce, so how much information can a channel of a given bandwidth carry, and could speech be squeezed into less bandwidth?

His starting point was a complaint about Fourier analysis. A signal can be described as a function of time or as a function of frequency (a spectrum spread over all time). Neither matches how we hear: we perceive a *sequence of tones*, which is something like a musical score, localised in both time and frequency at once. Gabor wanted a description that was local in both.

**Was it 1D? Yes.** Everything in the 1946 paper concerns 1D signals in time: speech, music and communication waveforms. The 2D version came more than thirty years later (Chapter 2).

### The information diagram and the uncertainty relation

Gabor drew a plane with time on one axis and frequency on the other, which he called the *information diagram*. By analogy with Heisenberg's uncertainty principle in quantum mechanics, he showed that no signal can be arbitrarily concentrated in both time and frequency. The effective duration and effective bandwidth of a signal obey an inequality. In terms of the RMS widths of the energy $|g(t)|^2$ and $|G(f)|^2$:

$$\sigma_t\,\sigma_f \;\ge\; \frac{1}{4\pi}$$

(Gabor defined his "effective" widths differently, which changes the constant, but the idea is the same.)

### The elementary signal (the "logon")

Gabor then asked which signal reaches the bound with equality. The answer is a **harmonic oscillation modulated by a Gaussian**:

$$g(t) = \exp\!\left(-\frac{(t-t_0)^2}{2\sigma^2}\right)\, e^{\,j(2\pi f_0 t + \phi)}$$

This is what we now call a **Gabor atom**. Gabor called each one a *logon*, a quantum of information. It occupies one cell of the information diagram. He proposed tiling the plane with cells of area $\Delta t\,\Delta f = 1$ and representing any signal as a sum of atoms, one per cell, each with its own complex amplitude:

$$x(t) = \sum_{m}\sum_{k} c_{mk}\; g\!\left(t - m\Delta t\right) e^{\,j 2\pi k \Delta f\, t}$$

A signal of duration $T$ and bandwidth $F$ then needs about $T\!F$ logons, each carrying an amplitude and a phase. That count agrees with the Nyquist/Hartley count of degrees of freedom.

The figures below build the atom and check the claims numerically.

![A Gabor atom](../figures/01_gabor_atom.png)

The real part (cosine phase) is **even**, and the imaginary part (sine phase) is **odd**. Because the atom is complex, its spectrum is a single Gaussian bump at $+f_0$ with nothing at $-f_0$. Remember this one-sided spectrum: it becomes the deciding factor in Chapters 3 and 4.

![Uncertainty trade-off](../figures/01_uncertainty.png)

Squeeze the atom in time and its spectrum widens. The script measures both RMS widths and gets a product of $0.0796 = 1/4\pi$ for every width it tries, so a Gaussian sits exactly on the bound.

![Information diagram](../figures/01_information_diagram.png)

The cells can be tall and thin (good time resolution) or short and wide (good frequency resolution). Their area cannot shrink below 1.

## What happened next

Gabor never used the word "filter" in this sense. His atom was a *building block* for representing signals. Three later developments turned it into the tools in this tutorial:

1. **The Gabor transform.** Correlating a signal with atoms on a time-frequency grid is the short-time Fourier transform (STFT) with a Gaussian window. Computing the expansion coefficients $c_{mk}$ is harder than it looks, because the atoms are not orthogonal. Bastiaans worked out how in 1980.
2. **The Gabor filter.** Using one atom as a convolution kernel gives a band-pass filter with a Gaussian frequency response, the best possible trade-off between time and frequency localisation.
3. **Vision.** In 1980 Marčelja and Daugman noticed that the receptive fields of simple cells in the mammalian visual cortex look like Gabor functions, and Daugman generalised the atom to 2D. That is where Gabor filters became famous, and it is the subject of [Chapter 2](02_gabor_2d_vision.md).

## References

- D. Gabor, "Theory of communication. Part 1: The analysis of information," *J. IEE Part III: Radio and Communication Engineering* 93(26), 429–441 (1946). doi:10.1049/ji-3-2.1946.0074
- M. J. Bastiaans, "Gabor's expansion of a signal into Gaussian elementary signals," *Proc. IEEE* 68(4), 538–539 (1980).
- Nobel Prize in Physics 1971, Dennis Gabor, nobelprize.org.

> **Verification note.** The biography (dates, BTH 1933–1948, Imperial 1948, Nobel citation) and Gabor (1946) vol. 93 p. 429 were checked against online sources. The page range, the DOI, the three-part structure and the Bastiaans citation are from memory and were *not* checked online, so confirm them before you cite them.
