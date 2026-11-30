"""Shared helpers for the Gabor filter tutorial.

Everything the chapter scripts have in common lives here: 1D Gabor atoms and
filter banks, applying a bank to a signal, the complex-to-real conversion, data
loaders for WiSig and TorchSig, and the plot style.

Vocabulary follows GLOSSARY.md:
    Gabor atom        Gaussian-windowed complex exponential
    Gabor filter      a Gabor atom used as a convolution kernel (real or complex)
    Gabor response    the output sequence of one Gabor filter (one value per sample)
    Gabor coefficient one sample of a Gabor response (a single complex number)
    Gabor transform   a complex Gabor filter bank sampled on a time grid
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import fftconvolve, resample_poly

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
DATA = ROOT / "data"

# --------------------------------------------------------------------------- #
# 1D Gabor atoms and filter banks
# --------------------------------------------------------------------------- #


def filter_sigma_f(sigma_t: float) -> float:
    """Width (Hz) of a Gabor filter's frequency response.

    ``sigma_t`` is the standard deviation of the *amplitude* envelope
    exp(-t^2 / (2 sigma_t^2)), the parameter every function here takes. Its
    Fourier transform is also Gaussian, |H(f)| = exp(-(f - f0)^2 / (2 sigma_f^2)),
    with sigma_f = 1 / (2 pi sigma_t).

    The uncertainty relation is stated for the RMS widths of the *energy*
    |g|^2 and |G|^2. Those are sigma_t/sqrt(2) and sigma_f/sqrt(2), and their
    product is exactly 1 / (4 pi).
    """
    return 1.0 / (2.0 * np.pi * sigma_t)


def gabor_atom(
    fs: float,
    f0: float,
    sigma_t: float,
    kind: str = "complex",
    norm: str = "peak",
    n_sigmas: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Builds a 1D Gabor filter centred on t = 0.

    g(t) = exp(-t^2 / (2 sigma_t^2)) * exp(j 2 pi f0 t)

    Args:
        fs: Sample rate (Hz).
        f0: Centre frequency (Hz). May be negative for complex filters.
        sigma_t: RMS duration of the Gaussian envelope (s).
        kind: "complex" (the full atom), "even" (real part, cosine phase) or
            "odd" (imaginary part, sine phase).
        norm: "peak" scales the filter so a unit-amplitude complex tone at f0
            gives a response magnitude of 1. "energy" scales it to unit L2 norm.
        n_sigmas: Half-length of the kernel in envelope sigmas.

    Returns:
        (t, g): time axis in seconds and the kernel taps.
    """
    half = int(np.ceil(n_sigmas * sigma_t * fs))
    t = np.arange(-half, half + 1) / fs
    envelope = np.exp(-(t**2) / (2 * sigma_t**2))
    atom = envelope * np.exp(1j * 2 * np.pi * f0 * t)

    if kind == "complex":
        g = atom
        peak_gain = envelope.sum()
    elif kind == "even":
        g = atom.real
        peak_gain = envelope.sum() / 2  # cos = (e^{+j} + e^{-j}) / 2
    elif kind == "odd":
        g = atom.imag
        peak_gain = envelope.sum() / 2
    else:
        raise ValueError(f"unknown kind {kind!r}")

    if norm == "peak":
        g = g / peak_gain
    elif norm == "energy":
        g = g / np.linalg.norm(g)
    else:
        raise ValueError(f"unknown norm {norm!r}")
    return t, g


def gabor_bank(
    fs: float,
    centres: np.ndarray,
    sigma_t: float,
    kind: str = "complex",
    norm: str = "peak",
) -> np.ndarray:
    """A linear (constant-bandwidth) Gabor filter bank.

    Every filter shares the same sigma_t, so every filter has the same
    bandwidth. Sampled on a time grid, this bank *is* the Gabor transform.

    Returns:
        Array of shape (len(centres), n_taps).
    """
    return np.stack([gabor_atom(fs, f0, sigma_t, kind, norm)[1] for f0 in centres])


def gabor_response(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Convolves a signal with one Gabor filter ('same' length output).

    The result is the Gabor response: one complex value per input sample.
    """
    return fftconvolve(x, g, mode="same")


def apply_bank(x: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """Applies every filter in a bank. Returns shape (n_filters, len(x))."""
    full = fftconvolve(x[np.newaxis, :], bank, mode="full", axes=1)
    start = (bank.shape[1] - 1) // 2  # kernels are centred on t = 0
    return full[:, start : start + len(x)]


def gabor_coefficient(x: np.ndarray, fs: float, t0: float, f0: float, sigma_t: float) -> complex:
    """One Gabor coefficient: the inner product <x, atom at (t0, f0)>.

    Computed directly as a sum over the signal, so the scripts can show that it
    equals sample t0 of the Gabor response (with peak normalisation).
    """
    n = np.arange(len(x))
    t = n / fs - t0
    envelope = np.exp(-(t**2) / (2 * sigma_t**2))
    atom = envelope * np.exp(1j * 2 * np.pi * f0 * t)
    return np.vdot(atom, x) / envelope.sum()  # vdot conjugates the atom


def frequency_response(g: np.ndarray, fs: float, n_fft: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Frequency response of a kernel over [-fs/2, fs/2). Returns (f, H)."""
    H = np.fft.fftshift(np.fft.fft(g, n_fft))
    f = np.fft.fftshift(np.fft.fftfreq(n_fft, 1 / fs))
    return f, H


# --------------------------------------------------------------------------- #
# Complex-to-real conversion
# --------------------------------------------------------------------------- #


def iq_to_real_if(x: np.ndarray, shift: bool = True) -> np.ndarray:
    """Complex-to-real conversion: I/Q at fs -> real IF signal at 2*fs.

    1. Upsample by 2 (polyphase interpolation with a low-pass filter).
    2. Shift the band up by a quarter of the new sample rate: multiply by
       exp(j*pi*n/2) = [1, j, -1, -j, ...].
    3. Keep the real part.

    With ``shift=False`` step 2 is skipped. That is the classic mistake: the
    negative frequencies fold onto the positive ones and the signal is lost.
    """
    up = resample_poly(x, 2, 1)
    if shift:
        n = np.arange(len(up))
        up = up * np.exp(1j * np.pi * n / 2)
    return up.real


def real_if_to_iq(r: np.ndarray) -> np.ndarray:
    """Inverse of iq_to_real_if: real IF at 2*fs -> I/Q at fs.

    Shift down by a quarter of the sample rate, then low-pass and decimate by 2
    (resample_poly does both). The factor 2 restores the amplitude lost when the
    real part discarded half the energy.
    """
    n = np.arange(len(r))
    shifted = 2 * r * np.exp(-1j * np.pi * n / 2)
    return resample_poly(shifted, 1, 2)


# --------------------------------------------------------------------------- #
# Data loaders
# --------------------------------------------------------------------------- #

WISIG_FS = 25e6


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Unpickler that only rebuilds numpy arrays.

    WiSig ships as a pickle, and a pickle can run arbitrary code on load. This
    unpickler refuses any global except the three numpy ones the file needs.
    """

    _ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module: str, name: str):
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")
        if module == "numpy.core.multiarray":
            module = "numpy._core.multiarray"
        return super().find_class(module, name)


def load_wisig(path: Path | str = DATA / "SingleDay.pkl") -> dict:
    """Loads a WiSig subset pickle.

    Layout: data[tx][rx][day][equalized] -> (n_signals, 256, 2) float array of
    I and Q at 25 Msps. ``equalized`` is 0 for raw and 1 for equalized.
    """
    with open(path, "rb") as f:
        return _NumpyOnlyUnpickler(f).load()


def wisig_iq(dataset: dict, tx: int = 0, rx: int = 0, equalized: bool = False, day: int = 0) -> np.ndarray:
    """Returns WiSig signals as complex I/Q, shape (n_signals, 256)."""
    arr = dataset["data"][tx][rx][day][int(equalized)]
    return arr[..., 0] + 1j * arr[..., 1]


def torchsig_80211a(n_signals: int = 8, num_samples: int = 256, fs: float = WISIG_FS, seed: int = 0) -> np.ndarray:
    """Clean simulated 802.11a frames from TorchSig, matched to WiSig.

    TorchSig builds the frame (STF -> LTF -> SIGNAL -> DATA) at 4x oversampling
    of the 20 MHz channel, i.e. 80 Msps. We resample 80 -> 25 Msps and keep the
    first ``num_samples`` samples, which is the same window WiSig stores: the
    start of the preamble. No impairments or noise are added.
    """
    from torchsig.signals.builders.wifi import wifi_80211a_modulator_baseband

    rng = np.random.default_rng(seed)
    base_fs = 80e6
    need = int(np.ceil(num_samples * base_fs / fs)) + 400
    out = []
    for _ in range(n_signals):
        frame = wifi_80211a_modulator_baseband("data", "qpsk", need, 4, rng)
        frame = resample_poly(frame, 5, 16)  # 80 Msps * 5/16 = 25 Msps
        out.append(frame[:num_samples])
    return np.array(out)


def toy_iq(fs: float = WISIG_FS, N: int = 1024, seed: int = 0) -> np.ndarray:
    """The toy I/Q signal used in chapters 3 and 4. Every feature has a known answer.

    * a tone at +3 MHz, amplitude 0.5, always on
    * a linear chirp from -10 to +10 MHz over samples 100-500
    * a 1 Msym/s BPSK burst centred at -6 MHz over samples 600-950
    * a little complex white noise
    """
    rng = np.random.default_rng(seed)
    n = np.arange(N)
    t = n / fs
    tone = 0.5 * np.exp(1j * 2 * np.pi * 3e6 * t)
    chirp_on = (n >= 100) & (n < 500)
    tc = t - t[100]
    rate = 20e6 / (400 / fs)  # Hz per second: 20 MHz over 400 samples
    chirp = chirp_on * np.exp(1j * 2 * np.pi * (-10e6 * tc + 0.5 * rate * tc**2))
    sps = int(fs / 1e6)
    symbols = rng.choice([-1.0, 1.0], N // sps + 1)
    bpsk_on = (n >= 600) & (n < 950)
    bpsk = bpsk_on * np.repeat(symbols, sps)[:N] * np.exp(1j * 2 * np.pi * -6e6 * t)
    noise = 0.02 * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    return tone + chirp + bpsk + noise


def unit_power(x: np.ndarray) -> np.ndarray:
    """Scales each row to unit average power."""
    p = np.mean(np.abs(x) ** 2, axis=-1, keepdims=True)
    return x / np.sqrt(p)


# --------------------------------------------------------------------------- #
# Plot style
# --------------------------------------------------------------------------- #

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

# One hue, light -> dark, for magnitudes.
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#9cc4f0", BLUE, "#0b2e5c"])
# Two hues with a neutral midpoint, for signed values (kernels, real parts).
DIV = LinearSegmentedColormap.from_list("div_ob", [ORANGE, "#f0f0f0", BLUE])


def setup_style() -> None:
    """A quiet house style: thin lines, recessive grid, text in text inks."""
    FIGURES.mkdir(exist_ok=True)
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 130,
            "savefig.bbox": "tight",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": TEXT2,
            "axes.labelcolor": TEXT,
            "axes.linewidth": 0.6,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": mpl.cycler(color=[BLUE, ORANGE, AQUA]),
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.4,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "legend.frameon": False,
            "image.cmap": "seq_blue",
        }
    )
    mpl.colormaps.register(SEQ, force=True)
    mpl.colormaps.register(DIV, force=True)


def save(fig: plt.Figure, name: str) -> None:
    path = FIGURES / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)}")


def db(x: np.ndarray, floor: float = -60.0) -> np.ndarray:
    """Magnitude in dB relative to the maximum, clipped at ``floor``."""
    m = np.abs(x)
    return np.maximum(20 * np.log10(m / m.max() + 1e-12), floor)


def tf_image(ax, R: np.ndarray, centres: np.ndarray, title: str, floor: float = -50, extent_n: int | None = None):
    """Plots a Gabor transform magnitude in dB: time on x, filter centre (MHz) on y."""
    nmax = R.shape[1] if extent_n is None else extent_n
    im = ax.imshow(db(R, floor), aspect="auto", origin="lower", cmap="seq_blue", vmin=floor, vmax=0,
                   extent=(0, nmax, centres[0] * 1e-6, centres[-1] * 1e-6), interpolation="nearest")
    ax.set(title=title, xlabel="sample n", ylabel="filter centre f₀ (MHz)")
    ax.grid(False)
    return im
