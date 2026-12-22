"""Closed-form performance, used as the reference for every simulated curve."""

from math import erfc, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sdrsim.signal import from_db, to_db


def q_function(x: ArrayLike) -> NDArray[np.float64]:
    """Q(x), the probability that a standard normal variable exceeds x."""
    x = np.asarray(x, dtype=float)
    return np.array([0.5 * erfc(v / sqrt(2)) for v in x.ravel()]).reshape(x.shape)


def ber_qpsk_awgn(ebn0_db: ArrayLike) -> NDArray[np.float64]:
    """Gray QPSK in white noise with perfect synchronization: Pb = Q(sqrt(2 Eb/N0))."""
    return q_function(np.sqrt(2 * from_db(ebn0_db)))


def ber_qpsk_phase_error(ebn0_db: ArrayLike, radians: float) -> NDArray[np.float64]:
    """Gray QPSK in white noise with a constant uncorrected phase error phi.

    Rotation leaks each rail into the other. Depending on the symbol, a bit's distance to its
    decision boundary scales by (cos phi - sin phi) or (cos phi + sin phi), equally often:

        Pb = 1/2 [Q(A (cos phi - sin phi)) + Q(A (cos phi + sin phi))],  A = sqrt(2 Eb/N0)
    """
    a = np.sqrt(2 * from_db(ebn0_db))
    c, s = np.cos(radians), np.sin(radians)
    return 0.5 * (q_function(a * (c - s)) + q_function(a * (c + s)))


def snr_dsb_sc(gamma_db: ArrayLike, radians: float = 0.0) -> NDArray[np.float64]:
    """Output SNR in dB of coherently detected DSB-SC: gamma cos^2(phi) for a phase error phi."""
    return np.asarray(gamma_db) + to_db(np.cos(radians) ** 2)


def snr_dsb_lc(gamma_db: ArrayLike, mu: float, message_power: float) -> NDArray[np.float64]:
    """Output SNR in dB of coherently detected DSB-LC, also the high-SNR limit of the envelope.

    Only the sidebands carry the message: gamma mu^2 Pm / (1 + mu^2 Pm), Pm = 1/2 for a tone.
    """
    sidebands = mu**2 * message_power
    return np.asarray(gamma_db) + to_db(sidebands / (1 + sidebands))
