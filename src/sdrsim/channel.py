"""Channel impairments on complex baseband signals.

Each function returns a new array and returns its input unchanged (in value) when switched off.
"""

import numpy as np
from numpy.typing import NDArray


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
