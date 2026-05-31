"""Engine order analyser.

Extracts per-order magnitudes A_h and positional deviations delta_h
from audio frames using frequency-aligned FFT analysis and
centroid-based order estimation (Sections II-A2 and II-A3).
"""

import numpy as np
from scipy.signal import get_window

from .utils import dsp


class EngineOrderAnalyser:
    """Spectral analyser for engine order extraction.

    For each audio frame the analyser:
    1. Adjusts the FFT size so that P fundamental periods fit in the
       Blackman window and each order lands on a fixed bin index (Eq. 3-4).
    2. Windows, zero-pads, and computes the magnitude/phase spectra.
    3. Estimates the true position of each order via weighted spectral
       centroid inside a tapered rectangular region (Eq. 5-6).
    4. Returns per-order magnitudes and deviations (Eq. 7).

    Args:
        config: Configuration dict (see ``config.DEFAULTS``).
    """

    def __init__(self, config: dict):
        self.cfg = config
        self.sample_rate = config["sample_rate"]
        self.window_type = config["window"]
        self.order_min = config["order_min"]
        self.order_max = config["order_max"]
        self.order_step = config["order_step"]
        self.taper_fraction = config["taper_fraction"]
        self.num_periods = config["num_periods"]
        self.zero_pad_factor = config["zero_pad_factor"]

        # Nominal order series: h in {0.5, 1.0, ..., 64.0}
        self.ideal_orders = np.arange(
            self.order_min,
            self.order_max + self.order_step,
            self.order_step,
        )

    def __call__(
        self, audio: np.ndarray, rpm: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run the analysis on a single angle-domain-resampled frame.

        Args:
            audio: Resampled audio, shape ``(channels, samples)``.
            rpm: Mean RPM of this frame (real-valued, e.g. 3200).

        Returns:
            magnitudes: Per-order magnitudes A_h, shape ``(n_orders,)``.
            deviations: Per-order deviations delta_h, shape ``(n_orders,)``.
        """
        self._adjust_fft_params(rpm)
        windowed = self._apply_analysis_window(audio)
        return self._extract_orders(windowed)

    # --- internal steps ---------------------------------------------------

    def _adjust_fft_params(self, rpm: float) -> None:
        """Set window length M and FFT size N for the current RPM (Eq. 3)."""
        f0 = rpm / 60.0
        self.M = round(self.sample_rate / f0 * self.num_periods)
        self.N = self.M * self.zero_pad_factor
        self.hM1 = (self.M + 1) // 2
        self.hM2 = self.M // 2
        # Bin index of the fundamental (b_1.0 = P * z)
        self.bin_f0 = f0 / self.sample_rate * self.N

    def _apply_analysis_window(self, audio: np.ndarray) -> np.ndarray:
        """Centre-extract, window with Blackman, and zero-phase zero-pad."""
        mid = audio.shape[-1] // 2
        x = audio[:, mid - self.hM2 : mid + self.hM1]

        w = get_window(self.window_type, self.M)
        w /= w.sum()
        xw = x * w[None, :]

        buf = np.zeros((audio.shape[0], self.N))
        buf[:, : self.hM1] = xw[:, self.hM2 :]
        buf[:, -self.hM2 :] = xw[:, : self.hM2]
        return buf

    def _extract_orders(
        self, audio_frame: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Estimate per-order magnitudes and deviations, averaged across channels."""
        mx_mc, _ = dsp.compute_fft(audio_frame)

        all_mags, all_devs = [], []
        for mx in mx_mc:
            mags, devs = self._centroid_order_estimation(mx)
            all_mags.append(mags)
            all_devs.append(devs)

        return np.mean(all_mags, axis=0), np.mean(all_devs, axis=0)

    def _centroid_order_estimation(
        self, mx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Centroid-based order estimation for a single channel (Eq. 5-7).

        Args:
            mx: Magnitude spectrum, shape ``(N_FFT // 2 + 1,)``.

        Returns:
            magnitudes: Per-order magnitudes A_h.
            deviations: Per-order deviations delta_h.
        """
        bin_f0 = self.bin_f0

        # Compute nominal bin positions for each order
        order_bins = (self.ideal_orders * bin_f0).astype(int)

        # Add boundary orders for region computation
        boundary_low = order_bins[0] // 2
        boundary_high = int(
            order_bins[-1] + self.order_step * bin_f0
        )
        extended_bins = np.concatenate(
            [[boundary_low], order_bins, [boundary_high]]
        )

        magnitudes = []
        peak_positions = []

        for i in range(1, len(extended_bins) - 1):
            current = int(np.clip(extended_bins[i], 0, mx.size))
            prev = int(np.clip(extended_bins[i - 1], 0, mx.size))
            nxt = int(np.clip(extended_bins[i + 1], 0, mx.size))

            # Symmetric region R_h (Eq. 5)
            offset_left = (current - prev) // 2
            offset_right = (nxt - current) // 2

            if offset_left + offset_right == 0:
                break

            segment = mx[current - offset_left : current + offset_right]

            # Tapered rect window w_h[k]
            win = dsp.tapered_rect_window(
                offset_left, offset_right, self.taper_fraction
            )
            weighted = segment * win

            # Spectral centroid (Eq. 6)
            centroid = dsp.spectral_centroid(weighted)
            mag = dsp.parabolic_mag_interpolation(segment, centroid)

            # Absolute bin position of centroid
            peak_positions.append(current - offset_left + centroid)
            magnitudes.append(np.clip(mag, 0, None))

        magnitudes = np.array(magnitudes)

        # Order deviations delta_h (Eq. 7)
        detected_orders = np.array(peak_positions) / bin_f0
        n = min(len(detected_orders), len(self.ideal_orders))
        deviations = detected_orders[:n] - self.ideal_orders[:n]
        magnitudes = magnitudes[:n]

        return magnitudes, deviations
