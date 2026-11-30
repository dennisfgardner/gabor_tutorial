# Chapter 2: 2D Gabor filters in computer vision

> Script: `python scripts/02_gabor_2d_vision.py` → `figures/02_*.png`

## From hearing to seeing

In the 1960s Hubel and Wiesel found that "simple cells" in the primary visual cortex (V1) respond to edges and bars at a particular orientation and position. In 1980 two papers proposed the same mathematical description of those cells:

- **Marčelja (1980)** pointed out that simple-cell receptive fields are well described by Gabor's elementary functions, and drew the link to Gabor's uncertainty argument.
- **Daugman (1980, 1985)** generalised the atom to two dimensions. He showed that 2D Gabor functions achieve the minimum joint uncertainty in position, spatial frequency *and* orientation, and proposed that this optimality is why V1 uses them.

Jones and Palmer (1987) then fitted 2D Gabor functions to measured cat simple cells and found good fits. Within a decade Gabor filters had become a standard tool in image processing:

| Application | Example |
|---|---|
| Texture analysis and segmentation | Turner (1986); Jain & Farrokhnia (1991) |
| Iris recognition | Daugman (1993): the *phase* of 2D Gabor responses, quantised to 2 bits, gives the "IrisCode" |
| Face recognition | Gabor "jets" at graph nodes (Lades et al. 1993; Wiskott et al. 1997) |
| Fingerprint enhancement | oriented even-symmetric Gabor filters tuned to the local ridge frequency |
| Image representation | Lee (1996), Gabor wavelets as a near-complete image code |

You're right that vision is the most widespread use. A footnote that matters for your future project: the first-layer filters that CNNs *learn* from natural images look strikingly like Gabor filters. That observation is what motivates initialising networks with Gabor kernels.

## The 2D Gabor filter

Rotate the coordinates by $\theta$, $x' = x\cos\theta + y\sin\theta$ and $y' = -x\sin\theta + y\cos\theta$, then multiply a 2D Gaussian envelope by a carrier running along $x'$:

$$g(x,y) = \exp\!\left(-\frac{x'^2 + \gamma^2 y'^2}{2\sigma^2}\right)\, e^{\,j(2\pi f x' + \psi)}$$

- $f$: spatial frequency of the carrier (cycles per pixel), or wavelength $\lambda = 1/f$
- $\theta$: orientation
- $\sigma$: size of the envelope. Larger means more cycles, sharper frequency tuning and coarser position.
- $\gamma$: aspect ratio of the envelope (1 = circular)
- $\psi$: phase offset. $\psi = 0$ gives the even (cosine) kernel and $\psi = -\pi/2$ gives the odd (sine) kernel.

![2D Gabor filter bank](../figures/02_kernels.png)

The even kernels (real part) are bar detectors, and the odd kernels (imaginary part) are edge detectors. A filter bank covers several orientations and frequencies.

## Real or complex in computer vision?

**Both appear, but the complex filter (an even/odd pair used together) is the default whenever the output is used as a feature.**

- **Complex**, used through its magnitude, the *Gabor energy*: texture features and face jets. The magnitude does not depend on the exact position of an edge within the envelope, so it is a stable feature. Phase is used too, in iris codes and in stereo/phase-based methods.
- **Real**, the even kernel alone: used when the output is an *image* rather than a feature, as in fingerprint ridge enhancement where you want the filtered ridges themselves.
- **Library APIs hide the distinction.** OpenCV's `cv2.getGaborKernel` returns a single real kernel with a phase argument `psi`, while scikit-image's `gabor_kernel` returns the complex kernel. They are the same thing, as the last figure in this chapter shows.

![One complex filter on an image](../figures/02_complex_response.png)

One complex filter ($\theta = 0°$, so the carrier runs horizontally and the filter responds to vertical structure) applied to the camera image. The response is itself a complex image. The real part (even filter) peaks *on* thin vertical lines, the imaginary part (odd filter) peaks *beside* them on edges, and the magnitude combines the two into a smooth "there is vertical structure here" map. The phase records where within that structure you are, and it is only meaningful where the magnitude isn't tiny.

**DC leakage of the even kernel.** The real part shows a faint tint over flat regions. That is because an even Gabor kernel does not sum exactly to zero: its DC gain is $e^{-(2\pi f\sigma)^2/2}$, about 4% for this filter. Low-frequency or small-$\sigma$ filters leak more DC. Texture pipelines often subtract the kernel's mean to make it exactly zero-mean. The odd kernel is antisymmetric, so it has no DC response at all.

![Orientation selectivity](../figures/02_orientation_bank.png)

The Gabor energy at four orientations on a brick wall. The long, nearly vertical mortar lines light up the 0° filter, and the short horizontal joints light up the 90° filter. The diagonal filters see little.

## Texture segmentation

This is the classic application (after Jain & Farrokhnia, 1991). Build a bank of 3 frequencies × 4 orientations, take the Gabor energy of each filter, average it locally, and cluster each pixel's 12-number feature vector with k-means. Only magnitudes are used, never phase.

![Texture segmentation](../figures/02_texture_segmentation.png)

The script reaches 88% pixel accuracy on a brick/grass/gravel mosaic. Two details matter more than any other choice:

- **The averaging window must be wider than the coarsest texture period.** With a smaller window the brick region splits along its own mortar lines. The first attempt at this figure did exactly that and scored 59%.
- Most of the remaining errors are at the boundaries, where the averaging window straddles two textures. That is the time/frequency trade-off from Chapter 1 again, now in space.

## OpenCV vs scikit-image

![OpenCV vs scikit-image](../figures/02_opencv_vs_skimage.png)

Two OpenCV kernels with $\psi = 0$ and $\psi = -\pi/2$ form a quadrature pair. Combining their responses as $\sqrt{\text{even}^2 + \text{odd}^2}$ reproduces scikit-image's complex magnitude with correlation 1.0000. A "real" Gabor filter in a library is half of a complex one.

## Takeaways for 1D

1. The useful object is the **complex** filter, even if it's implemented as two real kernels.
2. The **magnitude** (energy) is the robust feature, and the **phase** carries precise location.
3. The even kernel alone has DC leakage and a response that depends on phase.

[Chapter 3](03_gabor_1d_iq.md) takes these back to 1D, where I/Q data adds a twist that images don't have: negative frequencies.

## References

- S. Marčelja, "Mathematical description of the responses of simple cortical cells," *J. Opt. Soc. Am.* 70(11), 1297–1300 (1980). doi:10.1364/JOSA.70.001297
- J. G. Daugman, "Two-dimensional spectral analysis of cortical receptive field profiles," *Vision Research* 20(10), 847–856 (1980). doi:10.1016/0042-6989(80)90065-6
- J. G. Daugman, "Uncertainty relation for resolution in space, spatial frequency, and orientation optimized by two-dimensional visual cortical filters," *J. Opt. Soc. Am. A* 2(7), 1160–1169 (1985). doi:10.1364/JOSAA.2.001160
- J. P. Jones and L. A. Palmer, "An evaluation of the two-dimensional Gabor filter model of simple receptive fields in cat striate cortex," *J. Neurophysiol.* 58(6), 1233–1258 (1987).
- M. R. Turner, "Texture discrimination by Gabor functions," *Biol. Cybern.* 55, 71–82 (1986).
- A. K. Jain and F. Farrokhnia, "Unsupervised texture segmentation using Gabor filters," *Pattern Recognition* 24(12), 1167–1186 (1991).
- J. G. Daugman, "High confidence visual recognition of persons by a test of statistical independence," *IEEE TPAMI* 15(11), 1148–1161 (1993).
- M. Lades et al., "Distortion invariant object recognition in the dynamic link architecture," *IEEE Trans. Computers* 42(3), 300–311 (1993).
- L. Wiskott, J.-M. Fellous, N. Krüger, C. von der Malsburg, "Face recognition by elastic bunch graph matching," *IEEE TPAMI* 19(7), 775–779 (1997).
- T. S. Lee, "Image representation using 2D Gabor wavelets," *IEEE TPAMI* 18(10), 959–971 (1996).

> **Verification note.** Marčelja (1980) and Daugman (1985) were checked against the publisher (Optica) pages, and Daugman (1980) against a secondary citation. The others are from memory and were not checked online.
