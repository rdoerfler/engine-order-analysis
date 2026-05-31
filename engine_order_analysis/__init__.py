"""Engine order analysis: extract harmonic structure from engine recordings.

Provides pitch-adaptive spectral analysis for extracting per-order
magnitudes and positional deviations from engine audio recordings,
as described in:

    Doerfler & Wyse, "Analysis-Driven Procedural Generation of an Engine
    Sound Dataset with Embedded Control Annotations", EUSIPCO 2026.
"""

from .analyser import EngineOrderAnalyser
from .pipeline import run_analysis

__all__ = ["EngineOrderAnalyser", "run_analysis"]
