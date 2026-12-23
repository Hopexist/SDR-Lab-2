"""Closed-form performance, used as the reference for every simulated curve."""

from itertools import product
from math import erfc, sqrt
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sdrsim.digital.sync import loop_gains
from sdrsim.signal import ebn0_to_esn0_db, from_db, noise_variance, to_db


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


def ber_qpsk_rayleigh(ebn0_db: ArrayLike) -> NDArray[np.float64]:
    """Gray QPSK in Rayleigh fading with a known channel: 1/2 (1 - sqrt(g / (1 + g))).

    g is the mean Eb/N0. The BER falls only as 1/(4g), because deep fades dominate the errors.
    """
    g = from_db(ebn0_db)
    return 0.5 * (1 - np.sqrt(g / (1 + g)))


def ber_qpsk_rician(ebn0_db: ArrayLike, k: float) -> NDArray[np.float64]:
    """Gray QPSK in Rician fading with a known channel, for factor k (a ratio, not dB).

    Uses Q(x) = 1/pi times the integral of exp(-x^2 / (2 sin^2 t)) over 0 < t < pi/2. The average
    over the fading then has a closed form inside the integral, with u = g / sin^2 t:

        (1 + k) / (1 + k + u) exp(-k u / (1 + k + u))
    """
    t = (np.arange(2000) + 0.5) * np.pi / 4000
    u = from_db(ebn0_db)[..., np.newaxis] / np.sin(t) ** 2
    return 0.5 * np.mean((1 + k) / (1 + k + u) * np.exp(-k * u / (1 + k + u)), axis=-1)


def ber_qpsk_multipath(ebn0_db: ArrayLike, taps: ArrayLike) -> NDArray[np.float64]:
    """Gray QPSK with symbol-spaced echoes and no equalizer, for a real positive taps[0].

    Averages Q(distance to the boundary) over every pattern of interfering symbols, so it is
    exact. If the echoes can outweigh the direct path, the BER has a floor. Eb is the transmitted
    energy per bit; the taps are used as given.
    """
    taps = np.atleast_1d(taps)
    points = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j])
    interference = [np.dot(taps[1:], p) for p in product(points, repeat=len(taps) - 1)]
    a = np.sqrt(2 * from_db(ebn0_db))
    # The patterns are symmetric, so I alone, with a +1 sent, gives the BER of both rails.
    return np.mean([q_function(a * (taps[0].real + np.real(i))) for i in interference], axis=0)


def carrier_jitter(ebn0_db: ArrayLike, bandwidth: float, linewidth: float = 0.0) -> NDArray:
    """Phase error variance (rad^2) of the QPSK carrier loop, by linear theory.

        Bn T N0 + q / (2 kp),  q = 2 pi linewidth

    The first term is noise let in, which grows with the loop bandwidth Bn T. The second is phase
    noise the loop fails to follow, which shrinks with it. linewidth is in cycles per symbol.
    """
    kp, _ = loop_gains(bandwidth)
    n0 = noise_variance(ebn0_to_esn0_db(ebn0_db, 2))
    return bandwidth * n0 + 2 * np.pi * linewidth / (2 * kp)


def ber_qpsk_phase_jitter(ebn0_db: float, variance: float) -> float:
    """Gray QPSK at one Eb/N0 when the phase error is Gaussian with the given variance (rad^2)."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(40)
    errors = [ber_qpsk_phase_error(ebn0_db, x * np.sqrt(variance)) for x in nodes]
    return float(np.dot(weights, errors) / np.sum(weights))


def ber_qpsk_adc(ebn0_db: ArrayLike, bits: int, sps: int, loading: float = 3.0) -> NDArray:
    """Gray QPSK after `channel.adc`, treating rounding as extra white noise.

    Each rail gains step^2/12. This holds while the step is small next to the noise, so it fails
    at 1 or 2 bits. It also leaves out clipping.
    """
    n0 = noise_variance(ebn0_to_esn0_db(ebn0_db, 2))
    rail_rms = np.sqrt((1 / sps + n0) / 2)
    step = 2 * loading * rail_rms / 2**bits
    return q_function(np.sqrt(1 / (n0 + step**2 / 6)))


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
