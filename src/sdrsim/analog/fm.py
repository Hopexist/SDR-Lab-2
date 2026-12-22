"""Frequency modulation at complex baseband, with a phase-difference discriminator.

Messages are real with |m| <= 1. The peak frequency deviation is in Hz, and beta = deviation / W
for a message of bandwidth W.
"""

import numpy as np
from numpy.typing import NDArray

from sdrsim.analog.am import check_message
from sdrsim.filters import fir_filter

TAU = 75e-6
"""Emphasis time constant in seconds used in the Americas; 50e-6 elsewhere."""


def modulate(m: NDArray, deviation: float, fs: float) -> NDArray[np.complex128]:
    """s[n] = exp(j phi[n]) with phi[n] = 2 pi (deviation / fs) (m[0] + ... + m[n])."""
    check_message(m)
    if not 0 < deviation < fs / 2:
        raise ValueError(f"deviation must be between 0 and fs/2 = {fs / 2} Hz, got {deviation}")
    return np.exp(2j * np.pi * deviation / fs * np.cumsum(m))


def carson_bandwidth(deviation: float, bandwidth: float) -> float:
    """Carson's rule: about 99% of the power lies within 2 (deviation + W) Hz."""
    return 2 * (deviation + bandwidth)


def discriminate(x: NDArray, deviation: float, fs: float) -> NDArray[np.float64]:
    """Instantaneous frequency in units of the deviation.

    angle(x[n] conj(x[n-1])) is the phase step between samples. It never needs unwrapping as long
    as the frequency stays within +-fs/2. The first sample has no predecessor and is zero.
    """
    step = np.angle(x[1:] * np.conj(x[:-1]))
    return np.concatenate([[0.0], step * fs / (2 * np.pi * deviation)])


def demodulate(
    x: NDArray, deviation: float, fs: float, if_taps: NDArray, audio_taps: NDArray
) -> NDArray[np.float64]:
    """Channel (IF) filter, discriminator, audio filter.

    if_taps: lowpass with cutoff carson_bandwidth / 2. The discriminator is nonlinear, so noise
    outside the signal's band must go before it. audio_taps: lowpass with the message bandwidth.
    """
    return fir_filter(discriminate(fir_filter(x, if_taps), deviation, fs), audio_taps)


def preemphasize(m: NDArray, fs: float, tau: float = TAU) -> NDArray[np.float64]:
    """Boost high frequencies: the exact inverse of `deemphasize`.

    This raises peaks, so scale the result back to |m| <= 1 before modulating.
    """
    a = np.exp(-1 / (fs * tau))
    previous = np.concatenate([[0.0], m[:-1]])
    return (m - a * previous) / (1 - a)


def deemphasize(y: NDArray, fs: float, tau: float = TAU) -> NDArray[np.float64]:
    """First-order lowpass 1/(1 + j 2 pi f tau), which cuts the strong high-frequency noise.

    y[n] = a y[n-1] + (1 - a) x[n] with a = exp(-1/(fs tau)), run as a convolution with its
    impulse response, cut off where it has decayed to 1e-13.
    """
    a = np.exp(-1 / (fs * tau))
    h = (1 - a) * a ** np.arange(int(np.ceil(30 * fs * tau)))
    return np.convolve(y, h)[: len(y)]
