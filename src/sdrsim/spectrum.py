"""Power spectral density by Welch's method."""

import numpy as np
from numpy.typing import NDArray


def welch(
    x: NDArray, fs: float, nperseg: int = 1024
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Two-sided PSD of a complex baseband signal, in power per Hz.

    One long FFT gives a noisy estimate that does not improve with length. Welch averages |FFT|^2
    over half-overlapping Hann-windowed segments: fewer frequency bins, much less variance.
    Dividing by fs * sum(w^2) makes the PSD integrate to the signal power.

    Samples left over after the last full segment are ignored. The mean is not removed, so a DC
    offset or an AM carrier shows up at 0 Hz.

    Returns (frequencies in Hz from -fs/2 upward, PSD).
    """
    if not 2 <= nperseg <= len(x):
        raise ValueError(f"nperseg must be between 2 and len(x) = {len(x)}, got {nperseg}")
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(nperseg) / nperseg)
    step = nperseg - nperseg // 2
    # Index only the segments used. A sliding window view would span every offset, which is too
    # large to address on 32-bit systems, including Python in a browser.
    starts = np.arange(0, len(x) - nperseg + 1, step)
    segments = x[starts[:, np.newaxis] + np.arange(nperseg)]
    spectra = np.fft.fft(segments * window, axis=1)
    psd = np.mean(np.abs(spectra) ** 2, axis=0) / (fs * np.sum(window**2))
    return np.fft.fftshift(np.fft.fftfreq(nperseg, 1 / fs)), np.fft.fftshift(psd)
