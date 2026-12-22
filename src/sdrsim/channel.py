"""Channel impairments on complex baseband signals.

Each function returns a new array, equal to its input when the impairment is switched off.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


def awgn(x: NDArray, variance: float, rng: np.random.Generator) -> NDArray[np.complex128]:
    """Add circular complex white Gaussian noise of total variance `variance` per sample.

    Half the variance goes on I and half on Q. For a digital link with unit-energy symbols and
    pulses, use `signal.noise_variance(esn0_db)`.
    """
    if variance < 0:
        raise ValueError(f"variance must not be negative, got {variance}")
    scale = np.sqrt(variance / 2)
    noise = rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x))
    return x + scale * noise


def phase_offset(x: NDArray, radians: float) -> NDArray[np.complex128]:
    """Rotate the signal by a constant angle: x e^(j theta)."""
    return x * np.exp(1j * radians)


def frequency_offset(x: NDArray, hz: float, fs: float) -> NDArray[np.complex128]:
    """Shift the spectrum up by hz: x[n] e^(j 2 pi hz n / fs). The phase is zero at n = 0."""
    return x * np.exp(2j * np.pi * hz / fs * np.arange(len(x)))


def delay(x: NDArray, samples: float) -> NDArray[np.complex128]:
    """Delay by any number of samples, whole or fractional; negative values advance.

    A delay is a phase ramp in frequency, which is exact for band-limited signals. The FFT makes
    it circular: what leaves one end enters the other, so leave quiet space at the ends.
    """
    ramp = np.exp(-2j * np.pi * np.fft.fftfreq(len(x)) * samples)
    return np.fft.ifft(np.fft.fft(x) * ramp)


def fading_gains(count: int, k: float, rng: np.random.Generator) -> NDArray[np.complex128]:
    """Independent flat-fading gains with E|h|^2 = 1.

    k is the Rician factor: the power of the direct path over that of the scattered paths, as a
    ratio. k = 0 is Rayleigh fading, with no direct path. Multiply symbols by these gains, or
    repeat each one over a block for slow fading.
    """
    if k < 0:
        raise ValueError(f"k must not be negative, got {k}")
    direct = np.full(count, np.sqrt(k / (k + 1)), dtype=complex)
    return awgn(direct, 1 / (k + 1), rng)


def multipath(x: NDArray, taps: ArrayLike, spacing: int = 1) -> NDArray[np.complex128]:
    """Add echoes: y[n] = taps[0] x[n] + taps[1] x[n - spacing] + ...

    taps are complex path gains and spacing is in samples. The output keeps the input's length,
    aligned with the first path.
    """
    y = np.zeros(len(x), complex)
    for i, gain in enumerate(np.atleast_1d(taps)):
        late = i * spacing
        y[late:] += gain * x[: max(len(x) - late, 0)]
    return y


def clock_offset(x: NDArray, ppm: float) -> NDArray[np.complex128]:
    """Resample as if the receiver's clock ran slow by ppm parts per million: y[n] = x((1 + e) n).

    Interpolates with a 32-point windowed sinc. This suits signals below about 0.4 fs.
    """
    half = 16
    count = int((len(x) - 1) / (1 + ppm * 1e-6)) + 1
    position = np.arange(count) * (1 + ppm * 1e-6)
    nearest = np.floor(position).astype(int)
    padded = np.concatenate([np.zeros(half), x, np.zeros(half + 1)])
    y = np.zeros(count, complex)
    for k in range(-half + 1, half + 1):
        away = position - nearest - k
        window = 0.5 + 0.5 * np.cos(np.pi * away / half)
        y += padded[nearest + k + half] * np.sinc(away) * window
    return y


def phase_noise(
    x: NDArray, linewidth: float, fs: float, rng: np.random.Generator
) -> NDArray[np.complex128]:
    """Oscillator phase noise as a random walk, starting at zero phase.

    Each sample adds a Gaussian step of variance 2 pi linewidth / fs, which gives the carrier a
    Lorentzian line of the given full width at half maximum. Units of linewidth and fs must match.
    """
    if linewidth < 0:
        raise ValueError(f"linewidth must not be negative, got {linewidth}")
    steps = np.sqrt(2 * np.pi * linewidth / fs) * rng.standard_normal(len(x))
    steps[:1] = 0
    return x * np.exp(1j * np.cumsum(steps))


def iq_imbalance(x: NDArray, gain_db: float, phase_deg: float) -> NDArray[np.complex128]:
    """Mismatch of the Q path: gain g and a phase error phi away from exact quadrature.

    y = I + j g (Q cos phi + I sin phi) = a x + b conj(x), with a = (1 + g e^(j phi))/2 and
    b = (1 - g e^(-j phi))/2. The conj(x) part is an image, mirrored in frequency.
    """
    g = 10 ** (gain_db / 20) * np.exp(1j * np.radians(phase_deg))
    return (1 + g) / 2 * x + (1 - np.conj(g)) / 2 * np.conj(x)


def dc_offset(x: NDArray, offset: complex) -> NDArray[np.complex128]:
    """Add a constant, as local oscillator leakage does."""
    return x + offset


def quantize(x: NDArray, bits: int, full_scale: float) -> NDArray[np.complex128]:
    """ADC on each of I and Q: 2^bits levels over +-full_scale, clipping outside.

    The levels sit at odd multiples of step/2 (mid-rise), so 1 bit keeps only the sign.
    """
    if bits < 1 or full_scale <= 0:
        raise ValueError("bits must be at least 1 and full_scale positive")
    step = 2 * full_scale / 2**bits
    top = 2 ** (bits - 1)

    def rail(v: NDArray) -> NDArray:
        return (np.clip(np.floor(v / step), -top, top - 1) + 0.5) * step

    return rail(np.real(x)) + 1j * rail(np.imag(x))


def adc(x: NDArray, bits: int, loading: float = 3.0) -> NDArray[np.complex128]:
    """Quantize with the range set, as by a gain control, to `loading` times the rms of one rail.

    A small range clips peaks; a large one wastes levels.
    """
    return quantize(x, bits, loading * np.sqrt(np.mean(np.abs(x) ** 2) / 2))


Stage = Callable[[NDArray, np.random.Generator], NDArray]


@dataclass(frozen=True)
class Channel:
    """Impairments applied in order. Each stage is a function (x, rng) -> x.

    The physical order is propagation (fading, multipath), oscillators and clocks, noise, then
    the receiver's front end (IQ imbalance, DC offset, ADC).
    """

    stages: Sequence[Stage]

    def __call__(self, x: NDArray, rng: np.random.Generator) -> NDArray:
        for stage in self.stages:
            x = stage(x, rng)
        return x
