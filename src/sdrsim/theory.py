"""Closed-form performance, used as the reference for every simulated curve."""

from math import erfc, sqrt
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sdrsim.signal import from_db, to_db


def q_function(x: ArrayLike) -> NDArray[np.float64]:
    """Q(x), the probability that a standard normal variable exceeds x."""
    x = np.asarray(x, dtype=float)
    return np.array([0.5 * erfc(v / sqrt(2)) for v in x.ravel()]).reshape(x.shape)


def _erfc(x: NDArray) -> NDArray[np.float64]:
    return 2 * q_function(np.sqrt(2) * x)


def ber_qpsk_awgn(ebn0_db: ArrayLike) -> NDArray[np.float64]:
    """Gray QPSK in white noise with perfect synchronization: Pb = Q(sqrt(2 Eb/N0))."""
    return q_function(np.sqrt(2 * from_db(ebn0_db)))


def ebn0_db_qpsk(ber: float) -> float:
    """Eb/N0 in dB at which ideal QPSK reaches a given BER: the inverse of `ber_qpsk_awgn`.

    The implementation loss of a receiver is its actual Eb/N0 minus this, at the BER it measured.
    """
    return float(to_db(NormalDist().inv_cdf(1 - ber) ** 2 / 2))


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


def snr_fm(gamma_db: ArrayLike, beta: float, message_power: float) -> NDArray[np.float64]:
    """Output SNR in dB of FM above threshold: 3 beta^2 Pm gamma, with Pm = 1/2 for a tone."""
    return np.asarray(gamma_db) + to_db(3 * beta**2 * message_power)


def snr_fm_clicks(cnr_db: ArrayLike, beta: float) -> NDArray[np.float64]:
    """Output SNR in dB of FM with a full-scale tone, through the threshold (Rice's click model).

    cnr_db is the SNR in the Carson bandwidth B = 2 (beta + 1) W, so gamma = CNR 2 (beta + 1).
    With frequencies in units of W, the output noise is the sum of
      - smooth noise, 1/(3 gamma), which alone gives `snr_fm`;
      - clicks: each phase slip is an impulse of area 1 cycle, so R clicks per second add 2 R.
    For a carrier offset by f from the centre of a rectangular band, with r = B / sqrt(12):

        R = sqrt(r^2 + f^2) erfc(sqrt(rho (1 + f^2/r^2))) + f e^-rho erf(f sqrt(rho) / r)

    R is averaged over the tone's swing. Noise also shrinks the wanted output by (1 - e^-rho).
    The model takes the message as slow and clicks as separate events, so it is a guide, not an
    exact result, once the CNR is only a few dB.
    """
    cnr_db = np.asarray(cnr_db, dtype=float)
    rho = from_db(cnr_db)[..., np.newaxis]
    b = 2 * (beta + 1)
    r = b / np.sqrt(12)
    f = np.abs(beta * np.cos(2 * np.pi * (np.arange(360) + 0.5) / 360))
    rate = np.sqrt(r**2 + f**2) * _erfc(np.sqrt(rho * (1 + (f / r) ** 2)))
    rate = rate + f * np.exp(-rho) * (1 - _erfc(f * np.sqrt(rho) / r))
    clicks = 2 * np.mean(rate, axis=-1)
    rho = rho[..., 0]
    wanted = beta**2 / 2 * (1 - np.exp(-rho)) ** 2
    return to_db(wanted / (1 / (3 * rho * b) + clicks))


def deemphasis_gain_db(bandwidth: float, tau: float = 75e-6) -> float:
    """How much de-emphasis cuts FM output noise, in dB, above threshold.

    Discriminator noise has density f^2 up to W. De-emphasis multiplies it by 1/(1 + (f/f1)^2),
    with f1 = 1/(2 pi tau). The ratio of the integrals, with r = W/f1, is r^3 / (3 (r - atan r)).
    """
    r = 2 * np.pi * tau * bandwidth
    return float(to_db(r**3 / (3 * (r - np.arctan(r)))))
