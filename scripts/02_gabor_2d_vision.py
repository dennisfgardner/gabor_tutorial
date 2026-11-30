"""Chapter 2: 2D Gabor filters in computer vision.

Figures:
    02_kernels.png               a 2D complex Gabor filter bank (real and imaginary parts)
    02_complex_response.png      one complex filter on an image: real, imag, magnitude, phase
    02_orientation_bank.png      Gabor energy across orientations
    02_texture_segmentation.png  Gabor-energy features + k-means segment a texture mosaic
    02_opencv_vs_skimage.png     OpenCV's real kernel with psi=0 and psi=pi/2 is the same complex filter
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
from skimage import data
from skimage.filters import gabor_kernel

import gabor as G

G.setup_style()
print("Chapter 2")


def show(ax, img, title, cmap="gray", **kw):
    ax.imshow(img, cmap=cmap, **kw)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def filt(img, kernel):
    """2D convolution of an image with a (complex) kernel, same-size output."""
    return fftconvolve(img, kernel, mode="same")


thetas = np.deg2rad([0, 45, 90, 135])

# --------------------------------------------------------------------------- #
# Figure 1: the kernels
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(3, 4, figsize=(8, 6.4))
rows = [(0.08, "real", "f = 0.08 cyc/px, real part (even)"),
        (0.08, "imag", "f = 0.08 cyc/px, imaginary part (odd)"),
        (0.16, "real", "f = 0.16 cyc/px, real part (even)")]
for r, (freq, part, label) in enumerate(rows):
    for c, th in enumerate(thetas):
        k = gabor_kernel(freq, theta=th, sigma_x=6, sigma_y=6)
        k = getattr(k, part)
        v = np.abs(k).max()
        show(axes[r, c], k, f"θ = {np.rad2deg(th):.0f}°" if r == 0 else "", cmap="div_ob", vmin=-v, vmax=v)
for r, (_, _, label) in enumerate(rows):
    axes[r, 0].text(-0.08, 0.5, label, transform=axes[r, 0].transAxes, rotation=90,
                    ha="right", va="center", fontsize=8, color=G.TEXT)
fig.suptitle("A 2D complex Gabor filter bank: orientation × frequency", x=0.01, ha="left",
             fontsize=10, fontweight="bold")
fig.tight_layout(rect=(0.03, 0, 1, 0.95))
G.save(fig, "02_kernels.png")

# --------------------------------------------------------------------------- #
# Figure 2: one complex filter on an image
# --------------------------------------------------------------------------- #
img = data.camera().astype(float) / 255.0
img = img - img.mean()  # the even kernel has a small DC response; remove the mean so it doesn't bias the plot
k = gabor_kernel(0.1, theta=0, sigma_x=4, sigma_y=4)
resp = filt(img, k)

fig, axes = plt.subplots(1, 5, figsize=(13, 3))
show(axes[0], img, "input")
v = np.abs(resp.real).max()
show(axes[1], resp.real, "real part (even filter)", cmap="div_ob", vmin=-v, vmax=v)
show(axes[2], resp.imag, "imaginary part (odd filter)", cmap="div_ob", vmin=-v, vmax=v)
show(axes[3], np.abs(resp), "magnitude = Gabor energy", cmap="seq_blue")
# phase is meaningless where the magnitude is ~0, so blank those pixels
phase = np.where(np.abs(resp) > 0.1 * np.abs(resp).max(), np.angle(resp), np.nan)
show(axes[4], phase, "phase, where |response| is not tiny", cmap="twilight")
fig.suptitle("One complex Gabor filter (θ = 0°, f = 0.1 cyc/px): the response is a complex image",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.92))
G.save(fig, "02_complex_response.png")

# --------------------------------------------------------------------------- #
# Figure 3: orientation selectivity on a brick wall
# --------------------------------------------------------------------------- #
img = data.brick().astype(float) / 255.0
img = img - img.mean()
fig, axes = plt.subplots(1, 5, figsize=(13, 3))
show(axes[0], img, "input: brick wall")
mags = []
for ax, th in zip(axes[1:], thetas):
    m = np.abs(filt(img, gabor_kernel(0.05, theta=th, sigma_x=8, sigma_y=8)))
    mags.append(m)
vmax = max(m.max() for m in mags)
for ax, th, m in zip(axes[1:], thetas, mags):
    show(ax, m, f"|response|, θ = {np.rad2deg(th):.0f}°", cmap="seq_blue", vmin=0, vmax=vmax)
fig.suptitle("Gabor energy picks out structure at one orientation: long vertical mortar lines at 0°, short joints at 90°",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.92))
G.save(fig, "02_orientation_bank.png")

# --------------------------------------------------------------------------- #
# Figure 4: texture segmentation (after Jain & Farrokhnia, 1991)
# --------------------------------------------------------------------------- #
textures = [data.brick(), data.grass(), data.gravel()]
textures = [(t.astype(float) - t.mean()) / t.std() for t in textures]
N = 256
mosaic = np.zeros((N, N))
truth = np.zeros((N, N), int)
yy, xx = np.mgrid[:N, :N]
regions = [xx < N // 2, xx >= N // 2, (yy - N / 2) ** 2 + (xx - N / 2) ** 2 < (N / 4) ** 2]
for label, (tex, mask) in enumerate(zip(textures, regions)):
    mosaic[mask] = tex[:N, :N][mask]
    truth[mask] = label

freqs = [0.05, 0.1, 0.2]
features = []
for f in freqs:
    for th in thetas:
        sigma = 0.5 / f  # envelope scales with wavelength: same number of cycles per filter
        m = np.abs(filt(mosaic, gabor_kernel(f, theta=th, sigma_x=sigma, sigma_y=sigma)))
        # Local average energy. The window must be wider than the coarsest texture
        # period (the bricks), or the brick region splits along its mortar lines.
        features.append(gaussian_filter(m, 16))
features = np.stack(features, axis=-1)
X = features.reshape(-1, features.shape[-1])
X = (X - X.mean(0)) / X.std(0)
# k-means is sensitive to its start; keep the run with the lowest distortion
best_run = None
for seed in range(5):
    centroids, lab = kmeans2(X, 3, seed=seed, minit="++")
    distortion = np.sum((X - centroids[lab]) ** 2)
    if best_run is None or distortion < best_run[0]:
        best_run = (distortion, lab)
labels = best_run[1]
labels = labels.reshape(N, N)

# match cluster ids to truth ids for scoring and consistent colours
best, best_acc = None, 0
import itertools
for perm in itertools.permutations(range(3)):
    acc = np.mean(np.array(perm)[labels] == truth)
    if acc > best_acc:
        best, best_acc = perm, acc
labels = np.array(best)[labels]
print(f"  texture segmentation pixel accuracy: {best_acc:.1%}")

from matplotlib.colors import ListedColormap
cat = ListedColormap([G.BLUE, G.ORANGE, G.AQUA])
fig, axes = plt.subplots(1, 5, figsize=(13, 3))
show(axes[0], mosaic, "mosaic: brick | grass, gravel disc")
show(axes[1], truth, "ground truth", cmap=cat, vmin=0, vmax=2)
show(axes[2], features[..., 4 + 0], "feature: energy f=0.1, θ=0°", cmap="seq_blue")
show(axes[3], features[..., 8 + 2], "feature: energy f=0.2, θ=90°", cmap="seq_blue")
show(axes[4], labels, f"k-means on 12 features ({best_acc:.0%} correct)", cmap=cat, vmin=0, vmax=2)
fig.suptitle("Texture segmentation with a 3 × 4 Gabor filter bank: only the magnitudes are used",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.92))
G.save(fig, "02_texture_segmentation.png")

# --------------------------------------------------------------------------- #
# Figure 5: OpenCV's real kernels vs scikit-image's complex kernel
# --------------------------------------------------------------------------- #
img = data.camera().astype(float) / 255.0
freq, sigma, theta = 0.1, 4.0, 0.0
half = int(np.ceil(3 * sigma))
ksize = (2 * half + 1, 2 * half + 1)
even = cv2.getGaborKernel(ksize, sigma, theta, 1 / freq, 1.0, 0.0, ktype=cv2.CV_64F)
odd = cv2.getGaborKernel(ksize, sigma, theta, 1 / freq, 1.0, -np.pi / 2, ktype=cv2.CV_64F)
mag_cv = np.hypot(filt(img, even), filt(img, odd))
mag_sk = np.abs(filt(img, gabor_kernel(freq, theta=theta, sigma_x=sigma, sigma_y=sigma)))
corr = np.corrcoef(mag_cv.ravel(), mag_sk.ravel())[0, 1]
print(f"  OpenCV even/odd magnitude vs scikit-image complex magnitude: correlation {corr:.6f}")

fig, axes = plt.subplots(1, 4, figsize=(11, 3))
v = np.abs(even).max()
show(axes[0], even, "OpenCV kernel, ψ = 0 (even)", cmap="div_ob", vmin=-v, vmax=v)
show(axes[1], odd, "OpenCV kernel, ψ = −π/2 (odd)", cmap="div_ob", vmin=-v, vmax=v)
show(axes[2], mag_cv, "√(even² + odd²)", cmap="seq_blue")
show(axes[3], mag_sk, f"|scikit-image complex| (r = {corr:.4f})", cmap="seq_blue")
fig.suptitle("OpenCV returns one real kernel; two of them in quadrature are the complex filter",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.92))
G.save(fig, "02_opencv_vs_skimage.png")
