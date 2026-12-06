"""Stage 3a, the eye's optics: a round pupil with diffraction, the eye's longitudinal (axial) chromatic error as a defocus
per wavelength, an optional extra defocus, and the transverse chromatic error kept apart as a shift per wavelength.

Published forms used:
- Thibos, Ye, Zhang and Bradley 1992, "The chromatic eye", Applied Optics 31(19):3594-3600, Equation 3: the eye's
  refractive error R(lambda) = p - q / (lambda - c), lambda in micrometres, R in dioptres, with p = 1.68524, q = 0.63346,
  c = 0.21410. The defocus at lambda when the eye is focused at lambda_f is R(lambda) - R(lambda_f).
- Paraxial defocus wavefront W(r) = D r^2 / 2 (D in dioptres, r the pupil radius coordinate in metres).
- Prentice's rule for the transverse error: a pupil decentred by h (m) from the achromatic axis deviates a wavelength by
  h (R(lambda) - R(lambda_f)) radians.
- The eye's monochromatic wave aberrations as Zernike coefficients (OSA/ANSI standard: Z_n^m = N R_n^|m|(rho) cos(m
  theta) for m >= 0, sin(|m| theta) for m < 0, N = sqrt(2 (n + 1) / (1 + delta_m0)), coefficients in micrometres over a
  stated pupil diameter), added to the wavefront of every wavelength. Population values are the caller's.
Not modelled (stated): scatter, the Stiles-Crawford effect, the wavelength dependence of the Zernike terms other than
defocus.
"""
import math
import numpy as np

THIBOS_1992 = (1.68524, 0.63346, 0.21410)


def chromatic_defocus_D(wl_nm, focus_nm=570.0, pqc=THIBOS_1992):
    """Defocus (dioptres) of each wavelength relative to the focused one (Thibos 1992, Equation 3)."""
    p, q, c = pqc
    r = lambda lam: p - q / (np.asarray(lam, dtype=float) / 1000.0 - c)
    return r(wl_nm) - r(focus_nm)


def transverse_shift_deg(wl_nm, pupil_offset_mm, focus_nm=570.0, pqc=THIBOS_1992):
    """The transverse chromatic shift of each wavelength (degrees) for a pupil decentred by pupil_offset_mm along one axis
    (Prentice). retinal_image takes the offset as one number (horizontal) or (x, y) in mm; the two eyes' offsets are
    usually mirror images in visual space, so give each eye its own."""
    return np.degrees(pupil_offset_mm * 1e-3 * chromatic_defocus_D(wl_nm, focus_nm, pqc))


def zernike(n, m, rho, theta):
    """The OSA-normalised Zernike polynomial Z_n^m on the unit disc (rms 1 over the disc)."""
    am = abs(m)
    R = np.zeros_like(rho)
    for k in range((n - am) // 2 + 1):
        R += ((-1) ** k * math.factorial(n - k) / (math.factorial(k) * math.factorial((n + am) // 2 - k)
              * math.factorial((n - am) // 2 - k))) * rho ** (n - 2 * k)
    N = math.sqrt(2.0 * (n + 1) / (1.0 + (m == 0)))
    return N * R * (np.cos(m * theta) if m >= 0 else np.sin(am * theta))


def psf(wl_nm, pupil_mm, defocus_D, pixel_deg, size_px, oversample=4, zernike_um=None, zernike_pupil_mm=None):
    """The point spread of one wavelength on an image grid of pixel_deg, size_px x size_px (odd), sum 1. Computed by the
    Fourier transform of the pupil function on a finer grid (fine enough for the pupil's diffraction), then binned.
    zernike_um: {(n, m): coefficient in micrometres} defined over a pupil of zernike_pupil_mm (at least pupil_mm: the
    wavefront is evaluated on the smaller disc, which needs no rescaling). defocus_D is a refraction in dioptres
    (negative = myopic): defocus_D = -4 sqrt(3) c20 / r^2 (c20 in um, r the pupil radius in mm) gives the same point
    spread as the OSA coefficient c20."""
    lam = wl_nm * 1e-9
    a = pupil_mm * 1e-3 / 2.0
    pix = np.radians(pixel_deg)
    fine = min(pix, lam / (2.0 * 2.0 * a)) / oversample        # angular step: below Nyquist of the pupil's cutoff
    k = max(1, int(np.ceil(pix / fine)))
    fine = pix / k
    n_out = size_px * k
    M = 1 << int(np.ceil(np.log2(max(n_out, 64) * 2)))
    du = lam / (M * fine)                                       # pupil-plane step (m)
    u = (np.arange(M) - M // 2) * du
    U, V = np.meshgrid(u, u)
    r2 = U * U + V * V
    inside = r2 <= a * a
    # defocus_D is signed as a refraction (negative = myopic, as chromatic_defocus_D gives the blue end); in the OSA/ANSI
    # convention the Zernike terms below use, a myopic eye's defocus wavefront is positive (M = -4 sqrt(3) c20 / r^2),
    # so the defocus enters as -defocus_D r^2 / 2 (before 7 Dec 2026 it entered with the opposite sign, which showed
    # only together with even Zernike modes such as spherical aberration)
    wave = -defocus_D * r2 / 2.0
    if zernike_um:
        a0 = (zernike_pupil_mm or pupil_mm) * 1e-3 / 2.0
        if a0 < a - 1e-12:
            raise ValueError("the Zernike coefficients are defined over a smaller pupil than the one asked")
        rho = np.sqrt(r2) / a0
        th = np.arctan2(V, U)
        for (n, m), c in zernike_um.items():
            wave = wave + c * 1e-6 * zernike(n, m, rho, th)
    phase = 2.0 * np.pi * wave / lam
    P = np.where(inside, np.exp(1j * phase), 0.0)
    amp = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(P)))
    I = np.abs(amp) ** 2
    c0 = M // 2
    h = n_out // 2
    crop = I[c0 - h:c0 - h + n_out, c0 - h:c0 - h + n_out]
    binned = crop.reshape(size_px, k, size_px, k).sum(axis=(1, 3))
    return binned / binned.sum()


def retinal_image(radiance, wl_nm, pixel_deg, pupil_mm, focus_nm=570.0, extra_defocus_D=0.0, axial=True,
                  pupil_offset_mm=0.0, psf_size_px=None, zernike_um=None, zernike_pupil_mm=None):
    """Spectral radiance (H, W, n) in object space -> the retinal image (H, W, n), each wavelength blurred by its own point
    spread (axial chromatic defocus when axial is True, plus extra_defocus_D) and shifted by its transverse error. The
    image's units are kept (radiance as seen through the optics); the pupil area and the eye's transmission enter the
    cone catches (retina.py)."""
    radiance = np.asarray(radiance, dtype=float)
    H, W, n = radiance.shape
    # the point spread's default size follows the image's longer side (the image is padded with its own edge values
    # below, so a spread larger than the image does not wrap round); until 7 Dec 2026 it was capped at the shorter
    # side, which cut the spread short on a thin strip without a word
    m = int(max(H, W))
    psf_size_px = (m if m % 2 == 1 else m - 1) if psf_size_px is None else int(psf_size_px)
    if psf_size_px % 2 == 0:
        psf_size_px += 1
    out = np.empty_like(radiance)
    dD = chromatic_defocus_D(wl_nm, focus_nm) if axial else np.zeros(len(wl_nm))
    ox, oy = (pupil_offset_mm, 0.0) if np.ndim(pupil_offset_mm) == 0 else tuple(pupil_offset_mm)
    shift = transverse_shift_deg(wl_nm, ox, focus_nm) / pixel_deg          # along x (columns)
    shift_y = transverse_shift_deg(wl_nm, oy, focus_nm) / pixel_deg        # along y (rows grow downward)
    # the image is padded with its own edge values before the Fourier blur and cropped after, so light does not wrap
    # round from one side of the image to the other
    pad = psf_size_px // 2 + 1 + int(np.ceil(max(np.abs(shift).max(), np.abs(shift_y).max())))
    Hp, Wp = H + 2 * pad, W + 2 * pad
    fy = np.fft.fftfreq(Hp)[:, None]
    fx = np.fft.fftfreq(Wp)[None, :]
    for i, lam in enumerate(wl_nm):
        k = psf(lam, pupil_mm, dD[i] + extra_defocus_D, pixel_deg, psf_size_px, zernike_um=zernike_um,
                zernike_pupil_mm=zernike_pupil_mm)
        K = np.zeros((Hp, Wp))
        s = k.shape[0]
        K[:s, :s] = k
        K = np.roll(K, (-(s // 2), -(s // 2)), axis=(0, 1))
        F = np.fft.fft2(np.pad(radiance[..., i], pad, mode="edge")) * np.fft.fft2(K)
        if shift[i] != 0.0 or shift_y[i] != 0.0:
            F = F * np.exp(-2j * np.pi * (fx * shift[i] - fy * shift_y[i]))
        out[..., i] = np.real(np.fft.ifft2(F))[pad:pad + H, pad:pad + W]
    return out
