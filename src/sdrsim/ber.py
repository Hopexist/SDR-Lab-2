"""Monte Carlo bit error rate: links, stop rules and confidence intervals.

A link is any function (ebn0_db, n_bits, rng) -> number of bit errors among n_bits random bits.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike

from sdrsim import channel
from sdrsim.digital import qpsk
from sdrsim.digital.modem import Modem
from sdrsim.digital.sync import recover_carrier
from sdrsim.filters import rrc_taps
from sdrsim.signal import ebn0_to_esn0_db, noise_variance

Link = Callable[[float, int, np.random.Generator], int]


def wilson_interval(errors: int, bits: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for an error rate, valid when bit errors are independent.

    Unlike the usual p +- 1.96 sigma, it stays sensible with few errors: with none at all it
    gives a real upper bound instead of an interval of zero width.
    """
    if bits < 1 or not 0 <= errors <= bits:
        raise ValueError(f"need 0 <= errors <= bits and bits >= 1, got {errors} of {bits}")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = errors / bits
    scale = 1 + z**2 / bits
    centre = (p + z**2 / (2 * bits)) / scale
    half = z / scale * np.sqrt(p * (1 - p) / bits + z**2 / (4 * bits**2))
    low = 0.0 if errors == 0 else float(centre - half)
    high = 1.0 if errors == bits else float(centre + half)
    return low, high


@dataclass(frozen=True)
class BerPoint:
    """The measurement at one Eb/N0: `errors` wrong bits out of `bits`."""

    ebn0_db: float
    errors: int
    bits: int

    @property
    def ber(self) -> float:
        return self.errors / self.bits

    @property
    def interval(self) -> tuple[float, float]:
        """95% Wilson interval."""
        return wilson_interval(self.errors, self.bits)


def sweep(
    link: Link,
    ebn0_dbs: Iterable[float],
    seed: int,
    target_errors: int = 100,
    max_bits: int = 10_000_000,
    block_bits: int = 200_000,
) -> list[BerPoint]:
    """Measure the BER at each Eb/N0.

    Each point runs in blocks until it has target_errors errors or max_bits bits. The relative
    standard error is about 1/sqrt(errors): 10% at 100 errors. Stopping on errors also biases the
    estimate up, by at most about 1/errors, so use a fixed bit count for a strict comparison with
    theory (set target_errors above max_bits).

    Each point's generator is seeded from (seed, Eb/N0), so adding or removing points does not
    change the others. Two links swept with the same seed therefore see the same noise.
    """
    if min(target_errors, max_bits, block_bits) < 1:
        raise ValueError("target_errors, max_bits and block_bits must be at least 1")
    points = []
    for ebn0_db in ebn0_dbs:
        rng = np.random.default_rng([seed, _seed_key(ebn0_db)])
        errors = bits = 0
        while errors < target_errors and bits < max_bits:
            n_bits = min(block_bits, max_bits - bits)
            errors += link(ebn0_db, n_bits, rng)
            bits += n_bits
        points.append(BerPoint(float(ebn0_db), errors, bits))
    return points


def _seed_key(ebn0_db: float) -> int:
    """A non-negative integer for each Eb/N0, exact to 0.0001 dB."""
    return round((ebn0_db + 1000) * 10_000)


def qpsk_symbol_link(phase_error: float = 0.0) -> Link:
    """QPSK at one sample per symbol: map, rotate by phase_error (radians), add noise, decide."""

    def link(ebn0_db: float, n_bits: int, rng: np.random.Generator) -> int:
        bits = rng.integers(0, 2, n_bits)
        symbols = channel.phase_offset(qpsk.map_bits(bits), phase_error)
        variance = noise_variance(ebn0_to_esn0_db(ebn0_db, qpsk.BITS_PER_SYMBOL))
        received = channel.awgn(symbols, variance, rng)
        return int(np.count_nonzero(qpsk.demap(received) != bits))

    return link


def _qpsk_noise(ebn0_db: float) -> float:
    return float(noise_variance(ebn0_to_esn0_db(ebn0_db, qpsk.BITS_PER_SYMBOL)))


def qpsk_fading_link(k: float = 0.0) -> Link:
    """QPSK with an independent fade on every symbol and a receiver that knows each gain.

    k is the Rician factor, 0 for Rayleigh. Eb/N0 is the mean over the fading. Independent fades
    keep the confidence intervals valid; with slow fading, count fades rather than bits.
    """

    def link(ebn0_db: float, n_bits: int, rng: np.random.Generator) -> int:
        bits = rng.integers(0, 2, n_bits)
        symbols = qpsk.map_bits(bits)
        h = channel.fading_gains(len(symbols), k, rng)
        y = channel.awgn(h * symbols, _qpsk_noise(ebn0_db), rng)
        return int(np.count_nonzero(qpsk.demap(y * np.conj(h)) != bits))

    return link


def qpsk_multipath_link(taps: ArrayLike) -> Link:
    """QPSK with symbol-spaced echoes and no equalizer, synchronized to the first path."""

    def link(ebn0_db: float, n_bits: int, rng: np.random.Generator) -> int:
        bits = rng.integers(0, 2, n_bits)
        y = channel.multipath(qpsk.map_bits(bits), taps)
        y = channel.awgn(y, _qpsk_noise(ebn0_db), rng)
        return int(np.count_nonzero(qpsk.demap(y) != bits))

    return link


def qpsk_carrier_loop_link(bandwidth: float, linewidth: float) -> Link:
    """QPSK at one sample per symbol with oscillator phase noise, tracked by the carrier loop.

    linewidth is in cycles per symbol. The loop starts locked. A cycle slip rotates the rest of
    its block, and those errors are counted.
    """

    def link(ebn0_db: float, n_bits: int, rng: np.random.Generator) -> int:
        bits = rng.integers(0, 2, n_bits)
        x = channel.phase_noise(qpsk.map_bits(bits), linewidth, 1.0, rng)
        x = channel.awgn(x, _qpsk_noise(ebn0_db), rng)
        symbols, _ = recover_carrier(x, bandwidth)
        return int(np.count_nonzero(qpsk.demap(symbols) != bits))

    return link


def qpsk_waveform_link(
    sps: int = 4, beta: float = 0.35, span: int = 10, after_noise: channel.Stage | None = None
) -> Link:
    """QPSK with RRC pulses and a matched filter, sampled at exactly the right instants.

    after_noise models the receiver's front end, for example an ADC.
    """
    taps = rrc_taps(beta, sps, span)

    def link(ebn0_db: float, n_bits: int, rng: np.random.Generator) -> int:
        bits = rng.integers(0, 2, n_bits)
        x = qpsk.shape(qpsk.map_bits(bits), sps, taps)
        x = channel.awgn(x, _qpsk_noise(ebn0_db), rng)
        if after_noise:
            x = after_noise(x, rng)
        y = qpsk.matched_filter(x, taps)[(len(taps) - 1) // 2 :: sps][: n_bits // 2]
        return int(np.count_nonzero(qpsk.demap(y) != bits))

    return link


def qpsk_modem_link(
    modem: Modem | None = None,
    max_frequency: float = 0.05,
    before_noise: channel.Stage | None = None,
    after_noise: channel.Stage | None = None,
) -> Link:
    """The complete modem. Each block is one frame with its own random offsets.

    Delay is uniform over one symbol, phase over a full turn, and frequency within +-max_frequency
    cycles per symbol. Payload bits that never came out count as errors. The energy spent on the
    lead-in and preamble is not charged to Eb. before_noise and after_noise add impairments on
    either side of the noise, at modem.sps samples per symbol.
    """
    modem = modem or Modem()

    def link(ebn0_db: float, n_bits: int, rng: np.random.Generator) -> int:
        bits = rng.integers(0, 2, n_bits)
        x = channel.delay(modem.transmit(bits), rng.uniform(0, modem.sps))
        x = channel.frequency_offset(x, rng.uniform(-max_frequency, max_frequency), modem.sps)
        x = channel.phase_offset(x, rng.uniform(-np.pi, np.pi))
        if before_noise:
            x = before_noise(x, rng)
        x = channel.awgn(x, _qpsk_noise(ebn0_db), rng)
        if after_noise:
            x = after_noise(x, rng)
        got = modem.receive(x, n_bits).bits
        return int(np.count_nonzero(got != bits[: len(got)])) + n_bits - len(got)

    return link
