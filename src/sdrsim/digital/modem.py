"""A complete QPSK modem: frames in, bits out, with no help from the channel.

A frame is a lead-in for the loops to settle on, a known preamble, the payload, and a short tail:

    | lead-in (PN) | preamble (PN) | payload | tail |
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from sdrsim import channel
from sdrsim.digital import qpsk, sync
from sdrsim.filters import rrc_taps

TAIL_SYMBOLS = 8


@dataclass(frozen=True)
class Received:
    """Decoded bits, plus the signal after each stage for plots and tests."""

    bits: NDArray[np.int64]
    frequency: float
    """Estimated carrier offset, in cycles per symbol."""
    matched: NDArray[np.complex128]
    """Matched filter output after frequency correction, at sps samples per symbol."""
    timed: NDArray[np.complex128]
    """One sample per symbol, after timing recovery."""
    positions: NDArray[np.float64]
    """Where each of those symbols was taken from `matched`, in samples."""
    corrected: NDArray[np.complex128]
    """Symbols after carrier recovery."""
    phases: NDArray[np.float64]
    """Phase removed from each symbol, in radians."""
    payload_start: int
    """Index of the first payload symbol."""


@dataclass(frozen=True)
class Modem:
    """Settings shared by both ends. Frequencies are in cycles per symbol."""

    sps: int = 4
    beta: float = 0.35
    span: int = 10
    lead_in: int = 1024
    timing_bandwidth: float = 0.01
    carrier_bandwidth: float = 0.01
    max_frequency: float = 0.1
    taps: NDArray[np.float64] = field(init=False, repr=False, compare=False)
    preamble: NDArray[np.complex128] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "taps", rrc_taps(self.beta, self.sps, self.span))
        object.__setattr__(self, "preamble", qpsk.map_bits(sync.pn_bits(7, 128)))

    def transmit(self, bits: NDArray) -> NDArray[np.complex128]:
        """Build a frame around the payload bits and shape it, with unit energy per symbol."""
        filler = qpsk.map_bits(sync.pn_bits(15, 2 * (self.lead_in + TAIL_SYMBOLS)))
        symbols = np.concatenate(
            [filler[TAIL_SYMBOLS:], self.preamble, qpsk.map_bits(bits), filler[:TAIL_SYMBOLS]]
        )
        return qpsk.shape(symbols, self.sps, self.taps)

    def receive(self, x: NDArray, n_bits: int) -> Received:
        """Recover up to n_bits payload bits; fewer if the frame was found too late in x.

        x may have any constant level: it is scaled to Es = 1 first.
        """
        x = x / sync.estimate_level(x, self.sps, self.beta, self.max_frequency)
        # The matched filter comes first to cut noise before the 4th power, then again on the
        # corrected signal, because an offset pushes part of the spectrum out of the filter.
        rough = qpsk.matched_filter(x, self.taps)
        frequency = sync.estimate_frequency(rough, self.sps, self.max_frequency)
        centred = channel.frequency_offset(x, -frequency, self.sps)
        matched = qpsk.matched_filter(centred, self.taps)
        timed, positions = sync.recover_timing(matched, self.sps, self.beta, self.timing_bandwidth)
        corrected, phases = sync.recover_carrier(timed, self.carrier_bandwidth)
        start, turns = sync.find_frame(corrected, self.preamble)
        corrected = corrected * (-1j) ** turns
        payload_start = start + len(self.preamble)
        payload = corrected[payload_start : payload_start + n_bits // qpsk.BITS_PER_SYMBOL]
        return Received(
            qpsk.demap(payload), frequency, matched, timed, positions, corrected, phases,
            payload_start,
        )  # fmt: skip
