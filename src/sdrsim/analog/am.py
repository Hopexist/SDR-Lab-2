"""Amplitude modulation at complex baseband, with coherent and envelope detection.

Messages are real with |m| <= 1. The detectors take the taps of a lowpass with the message
bandwidth W; its output has edge transients of len(taps) - 1 samples or fewer at each end.
"""

import numpy as np
from numpy.typing import NDArray

from sdrsim.filters import fir_filter


def check_message(m: NDArray) -> None:
    """Reject messages that leave the range -1 to 1."""
    if np.max(np.abs(m), initial=0.0) > 1 + 1e-9:
        raise ValueError("message must stay within -1 to 1")


def modulate_sc(m: NDArray) -> NDArray[np.complex128]:
    """DSB-SC (suppressed carrier): s = m. All the power is message."""
    check_message(m)
    return m.astype(complex)


def modulate_lc(m: NDArray, mu: float) -> NDArray[np.complex128]:
    """DSB-LC (large carrier, broadcast AM): s = 1 + mu m, with modulation index mu.

    For mu <= 1 the signal never goes negative, so its envelope is the message plus a constant.
    """
    check_message(m)
    if mu <= 0:
        raise ValueError(f"mu must be positive, got {mu}")
    return (1 + mu * m).astype(complex)


def coherent(x: NDArray, taps: NDArray) -> NDArray[np.float64]:
    """Lowpass, then take the real part.

    Keeps only the noise in phase with the carrier. Needs the carrier phase: an error phi scales
    the output by cos phi.
    """
    return fir_filter(x, taps).real


def envelope(x: NDArray, taps: NDArray) -> NDArray[np.float64]:
    """Lowpass, take the magnitude, lowpass again. Needs no carrier phase.

    The first filter is the receiver's channel filter: the magnitude is nonlinear, so noise left
    outside the band would mix into it. The second removes the harmonics the magnitude creates.
    """
    return fir_filter(np.abs(fir_filter(x, taps)), taps)


def remove_carrier(y: NDArray, mu: float) -> NDArray[np.float64]:
    """Recover m from a detected 1 + mu m, for a message with zero mean.

    Trim the filter transients first, or they bias the mean.
    """
    return (y - np.mean(y)) / mu
