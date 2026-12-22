"""Gray-coded QPSK, mapping two bits to one of four points on the unit circle.

The first bit of each pair sets the sign of I and the second the sign of Q (0 -> +, 1 -> -).
So QPSK is two independent BPSK streams, and neighbouring points differ in a single bit: the
most likely symbol error costs one bit, not two.
"""

import numpy as np
from numpy.typing import NDArray

from sdrsim.filters import fir_filter

BITS_PER_SYMBOL = 2


def map_bits(bits: NDArray) -> NDArray[np.complex128]:
    """Map an even number of 0/1 bits to symbols (+-1 +- j)/sqrt(2), so that Es = 1."""
    bits = np.asarray(bits)
    if bits.ndim != 1 or len(bits) % 2:
        raise ValueError("bits must be a 1-D array of even length")
    if not np.all((bits == 0) | (bits == 1)):
        raise ValueError("bits must be 0 or 1")
    levels = 1.0 - 2.0 * bits
    return (levels[0::2] + 1j * levels[1::2]) / np.sqrt(2)


def demap(symbols: NDArray) -> NDArray[np.int64]:
    """Hard decisions: the signs of I and Q give the two bits."""
    bits = np.empty(2 * len(symbols), dtype=np.int64)
    bits[0::2] = symbols.real < 0
    bits[1::2] = symbols.imag < 0
    return bits


def shape(symbols: NDArray, sps: int, taps: NDArray) -> NDArray[np.complex128]:
    """Turn symbols into a waveform: one unit-energy pulse per symbol, sps samples apart.

    The pulse of symbol n peaks at sample (len(taps) - 1)/2 + n sps. The tails are kept, so the
    output has (len(symbols) - 1) sps + len(taps) samples.
    """
    impulses = np.zeros((len(symbols) - 1) * sps + 1, complex)
    impulses[::sps] = symbols
    return np.convolve(impulses, taps)


def matched_filter(x: NDArray, taps: NDArray) -> NDArray[np.complex128]:
    """Filter with the transmit pulse, which gives the best SNR at the symbol instants.

    A symmetric pulse is its own matched filter. The output is aligned with the input.
    """
    return fir_filter(x, taps)
