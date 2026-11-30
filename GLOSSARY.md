# Gabor Filters for RF I/Q

A tutorial that traces Gabor functions from Gabor's 1946 communication theory, through 2D computer vision, to 1D filtering of RF I/Q data for neural-network front ends.

## Language

### Gabor functions

**Gabor atom**:
A Gaussian-windowed complex exponential, the elementary signal that minimises the time-frequency uncertainty product.
_Avoid_: Logon (Gabor's original term; mention historically only), wavelet, Gabor function

**Gabor filter**:
A Gabor atom used as a convolution kernel; always qualified as **real** or **complex**.
_Avoid_: Gabor kernel (when the real/complex qualifier is missing)

**Real Gabor filter**:
The real part (even, cosine phase) or imaginary part (odd, sine phase) of a Gabor atom used alone as a kernel.
_Avoid_: Cosine Gabor without stating even/odd

**Complex Gabor filter**:
The full Gabor atom used as a kernel, equivalent to an even/odd real pair in quadrature.
_Avoid_: Quadrature pair (as a name for the filter itself)

**Gabor filter bank**:
A set of Gabor filters spanning centre frequency (1D) or centre frequency × orientation (2D).
_Avoid_: Gabor bank, filterbank (one word)

**Gabor transform**:
A short-time Fourier transform with a Gaussian window, which is the same as a complex Gabor filter bank sampled on a time grid.
_Avoid_: Gabor filter (when the whole time-frequency map is meant)

**Gabor response**:
The output sequence of a Gabor filter convolved with a signal: one complex value per time sample, described by its magnitude (energy) and phase.
_Avoid_: Gabor output, Gabor features (unless they're used as features)

**Gabor energy**:
The magnitude of a complex Gabor response, the phase-free measure of how much signal sits near the filter's centre frequency (and, in 2D, orientation).
_Avoid_: Gabor amplitude, Gabor power (unless squared)

**Gabor coefficient**:
A single complex number: the inner product of a signal with one Gabor atom at one time and centre frequency, which equals one sample of the Gabor response.
_Avoid_: Gabor output, Gabor value, coefficient (unqualified, since it can be confused with kernel taps)

### Data

**I/Q signal**:
Complex baseband samples, with in-phase (I) as the real part and quadrature (Q) as the imaginary part.
_Avoid_: Raw RF (I/Q has already been downconverted)

**Real IF signal**:
A real-valued signal at twice the I/Q sample rate whose band is centred at a quarter of the new sample rate, carrying the same information as the I/Q signal.
_Avoid_: Upconverted signal (implies mixing to an RF carrier), real signal (too vague)

**Complex-to-real conversion**:
Turning an I/Q signal into a real IF signal by upsampling by 2, shifting by +¼ of the new sample rate, and keeping the real part.
_Avoid_: Upconversion
