import numpy as np
import pytest
import scipy.signal as ss

from sdrsim import spectrum


def noise(n, variance, seed=0):
    rng = np.random.default_rng(seed)
    return np.sqrt(variance / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


@pytest.mark.parametrize("nperseg", [256, 255])
def test_welch_matches_scipy(nperseg):
    x = noise(10_000, 2.0)
    f, p = spectrum.welch(x, 48e3, nperseg)
    fr, pr = ss.welch(x, 48e3, "hann", nperseg, detrend=False, return_onesided=False)
    np.testing.assert_allclose(f, np.fft.fftshift(fr))
    np.testing.assert_allclose(p, np.fft.fftshift(pr), rtol=1e-10)


def test_white_noise_density_is_variance_over_fs():
    f, p = spectrum.welch(noise(400_000, 3.0), 1e6, 256)
    # About 3000 averaged segments; the mean over bins is far tighter than 1%.
    assert np.mean(p) == pytest.approx(3.0 / 1e6, rel=0.01)
    assert np.sum(p) * (f[1] - f[0]) == pytest.approx(3.0, rel=0.01)


def test_negative_frequency_tone_lands_on_the_negative_side():
    fs = 1000.0
    x = np.exp(-2j * np.pi * 125 * np.arange(8192) / fs)
    f, p = spectrum.welch(x, fs, 256)
    assert f[np.argmax(p)] == pytest.approx(-125.0)
    assert np.sum(p) * (f[1] - f[0]) == pytest.approx(1.0)


@pytest.mark.parametrize("nperseg", [1, 101])
def test_welch_rejects_bad_segment_length(nperseg):
    with pytest.raises(ValueError):
        spectrum.welch(np.ones(100), 1.0, nperseg)


def test_welch_does_not_build_a_view_of_every_offset(monkeypatch):
    """Such a view is too large to address on 32-bit systems, including Python in a browser."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("sliding_window_view used")

    monkeypatch.setattr(np.lib.stride_tricks, "sliding_window_view", refuse)
    spectrum.welch(np.ones(4096, complex), 1.0, 256)
