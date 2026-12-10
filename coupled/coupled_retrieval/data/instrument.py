"""Linear response operators for finite spectral bins."""

from __future__ import annotations

import numpy as np


def bin_response_matrix(wavelengths, lower_edges, upper_edges):
    """Integrate piecewise-linear transit depth under a top-hat response.

    A constant stellar spectrum and throughput are assumed. Integrating depth
    rather than radius preserves the definition of a transit measurement.
    Edges outside the native grid are rejected instead of extrapolated.
    """
    wave = np.asarray(wavelengths, dtype=float)
    lower = np.asarray(lower_edges, dtype=float)
    upper = np.asarray(upper_edges, dtype=float)
    if wave.ndim != 1 or wave.size < 2 or not np.all(np.diff(wave) > 0):
        raise ValueError("Native wavelengths must be strictly increasing.")
    if lower.shape != upper.shape or lower.ndim != 1:
        raise ValueError("Bin edges must be aligned one-dimensional arrays.")
    if not all(np.all(np.isfinite(a)) for a in (wave, lower, upper)):
        raise ValueError("Wavelengths and edges must be finite.")
    if np.any(lower >= upper) or np.any(lower < wave[0]) or np.any(upper > wave[-1]):
        raise ValueError("Bins must have positive width inside the native grid.")
    result = np.zeros((len(lower), len(wave)))
    for row, (left, right) in enumerate(zip(lower, upper, strict=True)):
        knots = np.concatenate(([left], wave[(wave > left) & (wave < right)], [right]))
        widths = np.diff(knots)
        quadrature = np.zeros(len(knots))
        quadrature[:-1] += widths / 2
        quadrature[1:] += widths / 2
        indexes = np.clip(
            np.searchsorted(wave, knots, side="right") - 1, 0, len(wave) - 2
        )
        fractions = (knots - wave[indexes]) / (wave[indexes + 1] - wave[indexes])
        np.add.at(result[row], indexes, quadrature * (1 - fractions))
        np.add.at(result[row], indexes + 1, quadrature * fractions)
        result[row] /= right - left
    return result
