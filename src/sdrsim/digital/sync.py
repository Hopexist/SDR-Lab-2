"""Synchronization for QPSK: frequency, symbol timing, carrier phase and frame start.

The timing and carrier loops share one design. A detector measures the error once per symbol, and
a proportional-plus-integral filter turns it into a correction. The proportional path removes an
offset, and the integral path a steady drift. Bandwidth is the noise bandwidth times the symbol
period (Bn T): wider loops lock faster and let more noise through.
"""

from math import cos, sin

import numpy as np
from numpy.typing import NDArray

DAMPING = 0.7071


def loop_gains(
    bandwidth: float, damping: float = DAMPING, detector_gain: float = 1.0
) -> tuple[float, float]:
    """Proportional and integral gains of a second-order loop with noise bandwidth Bn T.

        theta = Bn T / (zeta + 1/(4 zeta)),  d = 1 + 2 zeta theta + theta^2
        kp = 4 zeta theta / (d Kd),  ki = 4 theta^2 / (d Kd)

    detector_gain Kd is the detector's output per unit of error.
    """
    theta = bandwidth / (damping + 1 / (4 * damping))
    scale = (1 + 2 * damping * theta + theta**2) * detector_gain
    return 4 * damping * theta / scale, 4 * theta**2 / scale


def estimate_level(x: NDArray, sps: int, beta: float, max_offset: float) -> float:
    """Amplitude of the symbols, sqrt(Es), in a received waveform with white noise.

    The loops assume Es = 1, so the receiver divides by this. The band outside the signal, beyond
    (1 + beta)/2 + max_offset symbol rates, holds only noise. Its density gives N0, and then
    Es = sps (total power - N0). If roll-off and offset leave no such band, noise is not removed.

    x may have quiet space around the frame: only blocks of about 256 symbols with at least half
    the signal power of the strongest block count.
    """
    if not np.any(x):
        return 1.0
    f = np.fft.fftfreq(len(x), 1 / sps)
    idle = np.abs(np.fft.fft(x)[np.abs(f) > (1 + beta) / 2 + max_offset]) ** 2 / len(x)
    noise = float(np.mean(idle)) if len(idle) else 0.0
    samples = np.abs(x) ** 2
    blocks = np.array_split(samples, max(1, len(x) // (256 * sps)))
    signal = np.array([np.mean(block) for block in blocks]) - noise
    present = signal >= signal.max() / 2
    total = float(np.mean(np.concatenate([b for b, on in zip(blocks, present, strict=True) if on])))
    # With no signal the difference is around zero; the floor keeps the result usable.
    return float(np.sqrt(sps * max(total - noise, 1e-3 * total)))


def estimate_frequency(x: NDArray, fs: float, max_offset: float) -> float:
    """Coarse carrier frequency offset in the units of fs, by the 4th-power method.

    Every QPSK point satisfies s^4 = -1, so x^4 loses the data and keeps a tone at 4 times the
    offset. x is the matched filter output. Symbol transitions add weaker lines one symbol rate
    either side of the tone, so max_offset must be at most 1/8 of the symbol rate.
    """
    size = 4 * 2 ** int(np.ceil(np.log2(len(x))))
    spectrum = np.abs(np.fft.fft(x**4, size))
    f = np.fft.fftfreq(size, 1 / fs)
    peak = int(np.argmax(np.where(np.abs(f) <= 4 * max_offset, spectrum, 0)))
    # Fit a parabola through the peak and its neighbours to read between the bins.
    left, middle, right = spectrum[[peak - 1, peak, (peak + 1) % size]]
    curvature = left - 2 * middle + right
    fraction = 0.5 * (left - right) / curvature if curvature else 0.0  # zero only for silence
    return float((f[peak] + fraction * fs / size) / 4)


def gardner_error(before: NDArray, middle: NDArray, now: NDArray) -> NDArray[np.float64]:
    """Gardner timing error from two neighbouring symbols and the sample halfway between them.

    On a transition the halfway sample should be zero. Multiplying by the direction of the
    transition makes the sign mean late (+) or early (-). It does not depend on carrier phase.
    """
    return ((now - before) * np.conj(middle)).real


def gardner_gain(beta: float) -> float:
    """Slope of the mean Gardner error, per symbol period of delay, for Es = 1.

    For a raised-cosine pulse the mean error is 4 sin(pi b/2) / (pi (4 - b^2)) sin(2 pi tau/T).
    It vanishes with the roll-off b: without excess bandwidth there is nothing to lock to.
    """
    return 8 * np.sin(np.pi * beta / 2) / (4 - beta**2)


def recover_timing(
    x: NDArray, sps: int, beta: float, bandwidth: float = 0.01
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    """Sample a matched-filtered signal once per symbol, at instants found by a Gardner loop.

    Values between samples come from a cubic through the four nearest samples. Returns the symbols
    and the position of each in x, in samples.
    """
    kp, ki = loop_gains(bandwidth, detector_gain=gardner_gain(beta))
    samples = x.tolist()  # plain Python numbers are much faster to index one at a time
    last = len(samples) - 3

    def interpolate(position: float) -> complex:
        k = int(position)
        mu = position - k
        a, b, c, d = samples[k - 1 : k + 3]
        c1 = c - a / 3 - b / 2 - d / 6
        c2 = (a + c) / 2 - b
        c3 = (d - a) / 6 + (b - c) / 2
        return ((c3 * mu + c2) * mu + c1) * mu + b

    symbols, positions = [], []
    position = float(sps)
    drift = 0.0
    before = 0j
    while position < last:
        now = interpolate(position)
        middle = interpolate(position - sps / 2)
        symbols.append(now)
        positions.append(position)
        step = now - before
        error = step.real * middle.real + step.imag * middle.imag
        drift += ki * error
        position += sps * (1 - kp * error - drift)
        before = now
    return np.array(symbols), np.array(positions)


def recover_carrier(
    symbols: NDArray, bandwidth: float = 0.01
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    """Remove carrier phase and residual frequency with a decision-directed PLL.

    The error is the angle to the nearest QPSK point, so the loop can lock at any of four
    rotations, 90 degrees apart. `find_frame` sorts that out. Returns the corrected symbols and
    the phase removed from each, in radians.
    """
    kp, ki = loop_gains(bandwidth)
    values = np.empty(len(symbols), complex)
    phases = np.empty(len(symbols))
    phase = frequency = 0.0
    root_half = 0.5**0.5
    for n, symbol in enumerate(symbols.tolist()):
        z = symbol * complex(cos(phase), -sin(phase))
        values[n] = z
        phases[n] = phase
        # Im(z conj(d)) for the decision d = (+-1 +- j)/sqrt(2), about the angle for small errors.
        error = root_half * (
            (z.imag if z.real >= 0 else -z.imag) - (z.real if z.imag >= 0 else -z.real)
        )
        frequency += ki * error
        phase += frequency + kp * error
    return values, phases


def pn_bits(order: int, count: int) -> NDArray[np.int64]:
    """Bits of a maximal-length shift-register sequence, of period 2^order - 1 (order 7 or 15)."""
    tap = {7: 6, 15: 14}[order]
    state = [1] * order
    out = []
    for _ in range(count):
        out.append(state[-1])
        state = [state[-1] ^ state[tap - 1], *state[:-1]]
    return np.array(out)


def find_frame(symbols: NDArray, preamble: NDArray) -> tuple[int, int]:
    """Locate a known preamble by correlation.

    Returns the index of its first symbol and how many quarter turns the symbols are rotated.
    """
    correlation = np.correlate(symbols, preamble, mode="valid")
    start = int(np.argmax(np.abs(correlation)))
    turns = round(float(np.angle(correlation[start])) / (np.pi / 2)) % 4
    return start, turns
