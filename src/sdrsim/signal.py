"""Decibels, power, and the one place where Eb/N0, Es/N0 and per-sample SNR are converted.

A symbol carries k bits, so its energy is k times the bit energy:

    Es/N0 = Eb/N0 + 10 log10(k)   [dB]

With unit-energy pulses the symbol's energy is spread over sps samples, so the SNR of a single
sample is lower. The matched filter gathers that energy back:

    SNR = Es/N0 - 10 log10(sps)   [dB]
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def to_db(ratio: ArrayLike) -> NDArray[np.float64] | np.float64:
    """Convert a power ratio to dB: 10 log10(ratio)."""
    return 10 * np.log10(ratio)


def from_db(db: ArrayLike) -> NDArray[np.float64] | np.float64:
    """Convert dB to a power ratio: 10^(db/10)."""
    return np.power(10.0, np.asarray(db) / 10)


def power(x: ArrayLike) -> float:
    """Mean power of a real or complex signal: E|x|^2, so I and Q both count."""
    x = np.asarray(x)
    if x.size == 0:
        raise ValueError("cannot take the power of an empty signal")
    return float(np.mean(np.abs(x) ** 2))


def ebn0_to_esn0_db(ebn0_db: ArrayLike, bits_per_symbol: int) -> NDArray[np.float64] | np.float64:
    """Es/N0 in dB from Eb/N0 in dB."""
    if bits_per_symbol < 1:
        raise ValueError("bits_per_symbol must be at least 1")
    return np.asarray(ebn0_db) + to_db(bits_per_symbol)


def esn0_to_snr_db(esn0_db: ArrayLike, sps: int) -> NDArray[np.float64] | np.float64:
    """Per-sample SNR in dB from Es/N0 in dB, for unit-energy pulses at sps samples per symbol."""
    if sps < 1:
        raise ValueError("sps must be at least 1")
    return np.asarray(esn0_db) - to_db(sps)


def noise_variance(esn0_db: ArrayLike) -> NDArray[np.float64] | np.float64:
    """Total complex noise variance per sample, N0 = 1/(Es/N0), for Es = 1.

    Half goes on I and half on Q. It does not depend on sps, because pulses have unit energy.
    """
    return from_db(-np.asarray(esn0_db))


def analog_noise_variance(
    gamma_db: ArrayLike, signal_power: float, fs: float, bandwidth: float
) -> NDArray[np.float64] | np.float64:
    """Total complex noise variance per sample for an analog link at input SNR gamma.

    gamma = P / (Nc W) compares the signal power P with the noise in the message bandwidth W (Hz).
    The noise density is Nc = variance / fs, so variance = P fs / (gamma W).
    """
    return signal_power * fs / (from_db(gamma_db) * bandwidth)


def output_snr_db(received: NDArray, wanted: NDArray) -> float:
    """SNR of a real demodulated signal, counting everything that is not `wanted` as noise.

    Fits received = a wanted + b by least squares, so gain and DC offset don't matter, and returns
    the power of the fitted part over the power of the rest. Distortion counts as noise.
    """
    if len(received) != len(wanted):
        raise ValueError("received and wanted must have the same length")
    w = wanted - np.mean(wanted)
    r = received - np.mean(received)
    if not np.any(w):
        raise ValueError("wanted must not be constant")
    fitted = np.dot(r, w) / np.dot(w, w) * w
    return float(to_db(power(fitted) / power(r - fitted)))
