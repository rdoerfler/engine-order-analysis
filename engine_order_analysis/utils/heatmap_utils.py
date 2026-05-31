"""Heatmap plotting for engine order analysis results.

Generates magnitude-vs-RPM/torque and deviation-vs-RPM/torque heatmaps
from the JSON output of the analysis pipeline.
"""

import json

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter

matplotlib.use("Agg")

_FONTSIZE_LABEL = 14
_FONTSIZE_TITLE = 15
_DB_THRESHOLD = 50
_N_X_BINS = 256


def plot_heatmaps(json_path: str, save_dir: str, n_orders: int = 32) -> None:
    """Generate all four heatmap plots from a JSON results file.

    Produces: magnitudes vs RPM, magnitudes vs torque,
    deviations vs RPM, deviations vs torque.

    Args:
        json_path: Path to the JSON output from the analysis pipeline.
        save_dir: Directory to save PNG files into.
        n_orders: Number of orders to display (default 32 = orders 0.5-16.0).
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    base = os.path.join(save_dir, os.path.splitext(os.path.basename(json_path))[0])

    with open(json_path, "r") as f:
        data = json.load(f)

    stats = _parse_results(data)

    _plot_magnitudes(stats, "rpm", n_orders, f"{base}_mag-vs-rpm.png")
    _plot_magnitudes(stats, "torque", n_orders, f"{base}_mag-vs-torque.png")
    _plot_deviations(stats, "rpm", n_orders, f"{base}_dev-vs-rpm.png")
    _plot_deviations(stats, "torque", n_orders, f"{base}_dev-vs-torque.png")


def _parse_results(data: dict) -> dict:
    """Convert JSON results dict to structured numpy arrays keyed by (rpm, torque)."""
    stats = {}
    for key_str, entry in data.items():
        rpm, torque = map(int, key_str.split(","))
        mags = [np.array(m) for m in entry["magnitudes"]]
        devs = [np.array(d) for d in entry["deviations"]]
        stats[(rpm, torque)] = {"magnitudes": mags, "deviations": devs}
    return stats


def _build_heatmap(stats, x_axis, n_orders, value_key, aggregate_fn):
    """Build a 2D heatmap array interpolated to a uniform x-grid."""
    rpms = sorted({k[0] for k in stats})
    torques = sorted({k[1] for k in stats})

    if x_axis == "rpm":
        raw_x, y_vals, x_label = rpms, torques, "RPM"
        get_key = lambda x, y: (x, y)
    else:
        raw_x, y_vals, x_label = torques, rpms, "Torque (Nm)"
        get_key = lambda x, y: (y, x)

    raw_heatmap = {}
    for x_key in raw_x:
        row = np.full(n_orders, np.nan)
        for voice_idx in range(n_orders):
            vals = []
            for y_key in y_vals:
                key = get_key(x_key, y_key)
                if key in stats and stats[key][value_key]:
                    for arr in stats[key][value_key]:
                        if voice_idx < len(arr):
                            vals.append(arr[voice_idx])
            if vals:
                row[voice_idx] = aggregate_fn(vals)
        raw_heatmap[x_key] = row

    min_x, max_x = min(raw_x), max(raw_x)
    x_grid = np.linspace(min_x, max_x, _N_X_BINS)
    heatmap = np.full((n_orders, _N_X_BINS), np.nan)

    for vi in range(n_orders):
        xv, yv = [], []
        for x in raw_x:
            v = raw_heatmap[x][vi]
            if not np.isnan(v):
                xv.append(x)
                yv.append(v)
        if len(xv) >= 2:
            f = interp1d(xv, yv, kind="linear", bounds_error=False, fill_value=np.nan)
            heatmap[vi, :] = f(x_grid)

    return heatmap, min_x, max_x, x_label


def _smooth(data, sigma=1.0):
    mask = ~np.isnan(data)
    filled = np.where(mask, data, 0)
    smoothed = gaussian_filter(filled, sigma=sigma)
    weight = gaussian_filter(mask.astype(float), sigma=sigma)
    return np.where(weight > 0.1, smoothed / weight, np.nan)


def _plot_magnitudes(stats, x_axis, n_orders, save_path):
    global_max = 0
    for s in stats.values():
        for arr in s["magnitudes"]:
            global_max = max(global_max, np.max(arr))

    def agg(vals):
        v = np.array(vals) / max(global_max, 1e-10)
        v = np.maximum(v, 1e-10)
        db = 20 * np.log10(v)
        return max(np.mean(db), -_DB_THRESHOLD)

    heatmap, min_x, max_x, x_label = _build_heatmap(stats, x_axis, n_orders, "magnitudes", agg)

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.subplots_adjust(left=0.1, right=0.95, top=0.935, bottom=0.1)
    im = ax.imshow(heatmap, cmap="viridis", aspect="auto", extent=[min_x, max_x, n_orders, 0])
    ax.invert_yaxis()
    _format_y_axis(ax, n_orders)
    ax.set_title(f"Order Magnitudes vs {x_label}", fontsize=_FONTSIZE_TITLE, fontweight="bold")
    ax.set_xlabel(x_label, fontsize=_FONTSIZE_LABEL, labelpad=12)
    ax.set_ylabel("Engine Order", fontsize=_FONTSIZE_LABEL, labelpad=12)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Magnitude (dB)", fontsize=_FONTSIZE_LABEL, labelpad=12)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def _plot_deviations(stats, x_axis, n_orders, save_path):
    def agg(vals):
        return float(np.mean(vals))

    heatmap, min_x, max_x, x_label = _build_heatmap(stats, x_axis, n_orders, "deviations", agg)
    heatmap = _smooth(heatmap, sigma=1.0)

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.subplots_adjust(left=0.1, right=0.95, top=0.935, bottom=0.1)
    vmax = np.nanmax(np.abs(heatmap))
    display_range = vmax * 0.9
    norm = TwoSlopeNorm(vmin=-display_range, vcenter=0.0, vmax=display_range)
    im = ax.imshow(heatmap, cmap="viridis", aspect="auto", extent=[min_x, max_x, n_orders, 0], norm=norm)
    ax.invert_yaxis()
    _format_y_axis(ax, n_orders)
    ax.set_title(f"Order Deviations vs {x_label}", fontsize=_FONTSIZE_TITLE, fontweight="bold")
    ax.set_xlabel(x_label, fontsize=_FONTSIZE_LABEL, labelpad=12)
    ax.set_ylabel("Engine Order", fontsize=_FONTSIZE_LABEL, labelpad=12)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Order Deviation", fontsize=_FONTSIZE_LABEL, labelpad=12)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def _format_y_axis(ax, n_orders):
    ticks = np.arange(0, n_orders, 1) + 0.5
    labels = [f"{(i + 1) / 2:.1f}" for i in range(n_orders)]
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
