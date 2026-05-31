"""Audio data loading and frame segmentation."""

import os

import numpy as np
import librosa


class FrameSegmenter:
    """Splits multi-channel audio into fixed-size frames.

    Args:
        chunk_size: Frame length in samples (default 65536 = 4.096 s at 16 kHz).
    """

    def __init__(self, chunk_size: int = 65536):
        self.chunk_size = chunk_size
        self.half_left = (chunk_size + 1) // 2
        self.half_right = chunk_size // 2

    def __call__(self, x: np.ndarray) -> list[np.ndarray]:
        """Segment multi-channel audio into non-overlapping frames.

        Args:
            x: Audio array, shape ``(channels, samples)``.

        Returns:
            List of frames, each with shape ``(channels, chunk_size)``.
        """
        _, n_samples = x.shape
        if n_samples <= self.chunk_size:
            return [x]
        hop = self.chunk_size // 2
        centres = np.arange(self.half_left, n_samples - self.half_right, hop)
        return [x[:, c - self.half_left : c + self.half_right] for c in centres]


class AudioFileLoader:
    """Iterator over audio frames from a file or folder of WAV files.

    Each iteration yields ``(audio, rpm, torque)`` for one frame.

    Args:
        path: Path to a single WAV file or a folder of WAV files.
        sample_rate: Target sample rate for loading.
        chunk_size: Frame size in samples.
        audio_channels: Channel indices for engine audio.
        rpm_channel: Channel index for the RPM signal.
        torque_channel: Channel index for the torque signal.
    """

    def __init__(
        self,
        path: str,
        sample_rate: int = 16000,
        chunk_size: int = 65536,
        audio_channels: list[int] = (0, 1),
        rpm_channel: int = -2,
        torque_channel: int = -1,
    ):
        self.sample_rate = sample_rate
        self.segmenter = FrameSegmenter(chunk_size)
        self.audio_ch = audio_channels
        self.rpm_ch = rpm_channel
        self.torque_ch = torque_channel

        if os.path.isfile(path):
            self.files = [path]
        elif os.path.isdir(path):
            self.files = sorted(
                os.path.join(path, f)
                for f in os.listdir(path)
                if f.lower().endswith(".wav")
            )
        else:
            raise FileNotFoundError(f"Path not found: {path}")

        if not self.files:
            raise FileNotFoundError(f"No WAV files found in: {path}")

        self._file_idx = 0
        self._frames: list[np.ndarray] = []
        self._frame_idx = 0

    @property
    def current_file(self) -> str:
        return self.files[min(self._file_idx, len(self.files) - 1)]

    @property
    def progress(self) -> str:
        return (
            f"File {self._file_idx + 1}/{len(self.files)} "
            f"({os.path.basename(self.current_file)}), "
            f"frame {self._frame_idx}/{len(self._frames)}"
        )

    def __iter__(self):
        return self

    def __next__(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        while self._file_idx < len(self.files):
            if self._frame_idx >= len(self._frames):
                self._load_next_file()

            if self._frame_idx < len(self._frames):
                frame = self._frames[self._frame_idx]
                self._frame_idx += 1
                if self._frame_idx >= len(self._frames):
                    self._file_idx += 1
                if 0 in frame.shape:
                    continue
                return (
                    frame[self.audio_ch],
                    frame[self.rpm_ch],
                    frame[self.torque_ch],
                )
        raise StopIteration

    def _load_next_file(self) -> None:
        path = self.files[self._file_idx]
        raw, _ = librosa.load(path, sr=self.sample_rate, mono=False)
        self._frames = self.segmenter(raw)
        self._frame_idx = 0
        if not self._frames:
            self._file_idx += 1
