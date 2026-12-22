"""FIR filters: windowed-sinc lowpass, root-raised-cosine pulse, and delay-free filtering.

All designs are odd length and symmetric, so their delay is a whole number of samples,
(len(taps) - 1) / 2, and `fir_filter` can remove it exactly.
"""

import numpy as np
from numpy.typing import NDArray


def lowpass_taps(cutoff: float, fs: float, num_taps: int) -> NDArray[np.float64]:
    """Windowed-sinc lowpass with a Hamming window and unit gain at DC.

    The ideal lowpass has the impulse response 2 fc/fs sinc(2 fc n/fs), which never ends.
    The window cuts it to num_taps; the transition is about 3.3 fs/num_taps wide.

    cutoff: frequency of the -6 dB point, in Hz. fs: sample rate in Hz. num_taps: odd.
    """
    if not 0 < cutoff < fs / 2:
        raise ValueError(f"cutoff must be between 0 and fs/2 = {fs / 2} Hz, got {cutoff}")
    if num_taps < 1 or num_taps % 2 == 0:
        raise ValueError(f"num_taps must be odd and positive, got {num_taps}")
    n = np.arange(num_taps) - (num_taps - 1) / 2
    taps = np.sinc(2 * cutoff / fs * n) * np.hamming(num_taps)
    return taps / np.sum(taps)


def rrc_taps(beta: float, sps: int, span: int) -> NDArray[np.float64]:
    """Root-raised-cosine pulse, normalized to unit energy (sum of squares = 1).

    With x = t/T (time in symbols):

        h(x) = [sin(pi x (1 - b)) + 4 b x cos(pi x (1 + b))] / [pi x (1 - (4 b x)^2)]

    This is 0/0 at x = 0 and x = +-1/(4b), where the limits are used instead.

    beta: roll-off, 0 to 1. sps: samples per symbol. span: length in symbols, giving
    span * sps + 1 taps; span * sps must be even so that the peak falls on a sample.
    """
    if not 0 <= beta <= 1:
        raise ValueError(f"beta must be between 0 and 1, got {beta}")
    if sps < 1 or span < 1:
        raise ValueError("sps and span must be at least 1")
    if span * sps % 2:
        raise ValueError(f"span * sps must be even, got {span * sps}")

    half = span * sps // 2
    x = np.arange(-half, half + 1) / sps
    at_zero = x == 0
    at_corner = np.isclose(np.abs(4 * beta * x), 1.0, rtol=0, atol=1e-9)
    regular = ~(at_zero | at_corner)

    h = np.empty(len(x))
    h[at_zero] = 1 - beta + 4 * beta / np.pi
    if np.any(at_corner):
        a = np.pi / (4 * beta)
        h[at_corner] = (
            beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(a) + (1 - 2 / np.pi) * np.cos(a))
        )
    r = x[regular]
    numerator = np.sin(np.pi * r * (1 - beta)) + 4 * beta * r * np.cos(np.pi * r * (1 + beta))
    h[regular] = numerator / (np.pi * r * (1 - (4 * beta * r) ** 2))
    return h / np.sqrt(np.sum(h**2))


def fir_filter(x: NDArray, taps: NDArray) -> NDArray:
    """Convolve x with odd-length symmetric taps and remove the delay.

    Output sample n lines up with input sample n, and the lengths match. The signal is taken as
    zero outside its ends, so the first and last (len(taps) - 1)/2 samples are edge transients.
    """
    if len(taps) % 2 == 0:
        raise ValueError("taps must have odd length, so that the delay is a whole sample count")
    delay = (len(taps) - 1) // 2
    return np.convolve(x, taps)[delay : delay + len(x)]
