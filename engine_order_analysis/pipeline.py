"""Engine order analysis pipeline.

Orchestrates the full extraction workflow: loading audio, angle-domain
resampling, frequency-aligned FFT analysis, centroid-based order
estimation, and JSON export of per-order magnitudes and deviations.
"""

import json
import os
from collections import defaultdict

import numpy as np

from .config import DEFAULTS
from .analyser import EngineOrderAnalyser
from .dataloader import AudioFileLoader
from .utils.dsp_utils import angle_domain_resample, stat_metrics


def run_analysis(
    input_path: str,
    output_path: str | None = None,
    sample_rate: int = 16000,
    chunk_size: int = 65536,
    plot: bool = False,
) -> str:
    """Run the engine order analysis pipeline on one or more WAV files.

    Args:
        input_path: Path to a WAV file or folder of WAV files.
            Each file must contain at least 4 channels: stereo audio
            (channels 0-1), RPM (channel -2), torque (channel -1).
        output_path: Where to write the JSON results. Defaults to
            ``<input_basename>_engine_orders.json`` next to the input.
        sample_rate: Sample rate for loading audio (default 16 kHz).
        chunk_size: Analysis frame size in samples (default 65536).
        plot: If True, generate heatmap PNGs alongside the JSON output.

    Returns:
        Path to the written JSON file.
    """
    config = dict(DEFAULTS)
    config["sample_rate"] = sample_rate
    config["chunk_size"] = chunk_size

    # Resolve output path
    if output_path is None:
        if os.path.isfile(input_path):
            base = os.path.splitext(input_path)[0]
        else:
            base = os.path.join(input_path, os.path.basename(input_path.rstrip("/")))
        output_path = f"{base}_engine_orders.json"

    loader = AudioFileLoader(
        path=input_path,
        sample_rate=sample_rate,
        chunk_size=chunk_size,
        audio_channels=config["audio_channels"],
        rpm_channel=config["rpm_channel"],
        torque_channel=config["torque_channel"],
    )
    analyser = EngineOrderAnalyser(config)

    results: dict[tuple[int, int], dict] = defaultdict(
        lambda: {"magnitudes": [], "deviations": []}
    )

    frame_count = 0
    for audio, rpm, torque in loader:
        print(f"  {loader.progress}")

        mean_rpm, _, _ = stat_metrics(rpm)
        mean_torque, _, _ = stat_metrics(torque)

        # Convert normalised channel values to real units
        rpm_real = mean_rpm * config["rpm_scale"]
        torque_real = mean_torque * config["torque_scale"]

        # Skip invalid frames
        if np.min(rpm) * config["rpm_scale"] < 100:
            continue
        if rpm_real < config["min_rpm"]:
            continue

        # Angle-domain resampling (Eq. 1-2)
        audio_resampled = angle_domain_resample(audio, rpm, mean_rpm)

        # Frequency-aligned analysis (Eq. 3-7)
        magnitudes, deviations = analyser(audio_resampled, rpm_real)

        key = (int(rpm_real), int(torque_real))
        results[key]["magnitudes"].append(magnitudes)
        results[key]["deviations"].append(deviations)
        frame_count += 1

    # Serialise to JSON
    serialisable = {}
    for (rpm_key, torque_key), data in sorted(results.items()):
        key_str = f"{rpm_key},{torque_key}"
        serialisable[key_str] = {
            "magnitudes": [m.tolist() for m in data["magnitudes"]],
            "deviations": [d.tolist() for d in data["deviations"]],
        }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(serialisable, f, indent=2)

    print(
        f"\nAnalysed {frame_count} frames from {len(loader.files)} file(s).\n"
        f"Results saved to: {output_path}"
    )

    # Optional heatmap plots
    if plot:
        from .utils.heatmap_utils import plot_heatmaps

        plot_dir = os.path.splitext(output_path)[0] + "_plots"
        plot_heatmaps(output_path, plot_dir)
        print(f"Plots saved to: {plot_dir}/")

    return output_path
