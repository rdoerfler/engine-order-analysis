"""Signal processing utilities for engine order analysis.

Implements the DSP primitives described in the paper:
- Angle-domain resampling (Section II-A1)
- FFT computation
- Centroid-based order estimation helpers (Section II-A3)
- Parabolic magnitude interpolation
- Tapered rectangular window for centroid weighting
"""

import numpy as np
from scipy import interpolate


def compute_fft(audio_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute magnitude and phase spectra via real FFT.

    Args:
        audio_frame: Windowed audio, shape ``(channels, N_FFT)``.

    Returns:
        Tuple of magnitude spectrum and unwrapped phase spectrum,
        each with shape ``(channels, N_FFT // 2 + 1)``.
    """
    X = np.fft.rfft(audio_frame)
    return np.abs(X), np.unwrap(np.angle(X))


def angle_domain_resample(
    audio_frame: np.ndarray,
    rpm_envelope: np.ndarray,
    target_rpm: float,
) -> np.ndarray:
    """Resample audio into the angle domain so that f0 is held constant.

    Implements Equations (1)-(2): the read position is the cumulative sum
    of per-sample ratios ``target / f0[i]``, and the original signal is
    evaluated at these fractional positions via cubic-spline interpolation.

    Args:
        audio_frame: Input audio, shape ``(channels, samples)``.
        rpm_envelope: Instantaneous RPM envelope, shape ``(samples,)``.
        target_rpm: Target constant RPM (typically the frame mean).

    Returns:
        Repitched audio with stabilised fundamental, shape
        ``(channels, output_length)``.
    """
    ratio = target_rpm / rpm_envelope
    warped_indices = np.cumsum(ratio)

    max_idx = audio_frame.shape[1] - 1
    output_length = int(np.sum(warped_indices < max_idx))
    original_indices = np.arange(audio_frame.shape[1])

    repitched = np.zeros((audio_frame.shape[0], output_length))
    for ch in range(audio_frame.shape[0]):
        cs = interpolate.CubicSpline(original_indices, audio_frame[ch])
        repitched[ch] = cs(warped_indices[:output_length])

    return repitched


def tapered_rect_window(
    left_half: int,
    right_half: int,
    taper_fraction: float = 0.25,
) -> np.ndarray:
    """Rectangular window with sigmoid-tapered edges.

    Used as w_h[k] in Equation (6) to weight the magnitude spectrum
    around each order for unbiased centroid estimation.

    Args:
        left_half: Number of bins to the left of the order centre.
        right_half: Number of bins to the right of the order centre.
        taper_fraction: Fraction of each half that is tapered (0-1).

    Returns:
        Window array of length ``left_half + right_half``.
    """
    def _build_half(size, rising):
        taper_len = int(np.floor(taper_fraction * size))
        half = np.ones(size)
        if taper_len > 0:
            ramp = _sigmoid(np.linspace(-7, 7, taper_len))
            if rising:
                half[:taper_len] *= ramp
            else:
                half[-taper_len:] *= ramp[::-1]
        return half

    return np.concatenate((_build_half(left_half, rising=True),
                           _build_half(right_half, rising=False)))


def spectral_centroid(x: np.ndarray) -> float:
    """Weighted centroid of a non-negative array (Equation 6).

    Args:
        x: Windowed magnitude segment.

    Returns:
        Fractional index of the centroid.
    """
    total = np.sum(x) + np.finfo(float).eps
    com = np.sum(np.arange(len(x)) * x) / total
    return com if not np.isnan(com) else 0.0


def parabolic_mag_interpolation(mx: np.ndarray, fractional_pos: float) -> float:
    """Evaluate magnitude at a fractional bin position via three-point parabolic fit.

    Recovers A_h = |X[b_hat_h]| from the magnitude spectrum using
    parabolic interpolation around the centroid position.

    Args:
        mx: Magnitude spectrum segment.
        fractional_pos: Fractional bin index (from centroid).

    Returns:
        Interpolated magnitude value.
    """
    idx = int(fractional_pos)
    alpha = fractional_pos - idx

    val = mx[idx]
    lval = mx[max(0, idx - 1)]
    rval = mx[min(len(mx) - 1, idx + 1)]

    b = 0.5 * (rval - lval)
    a = 0.5 * (rval - 2 * val + lval)

    return val + b * alpha + a * alpha * alpha


def stat_metrics(x: np.ndarray) -> tuple[float, float, float]:
    """Compute mean, std, and max absolute difference of an array."""
    return float(np.mean(x)), float(np.std(x)), float(np.max(np.abs(np.diff(x))))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))
