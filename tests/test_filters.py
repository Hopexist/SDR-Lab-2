import numpy as np
import pytest
import scipy.signal as ss

from sdrsim import filters


def rrc_from_spectrum(beta, sps, span):
    """RRC pulse by integrating the square-root raised-cosine spectrum (no closed form used)."""
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    f = np.linspace(0, (1 + beta) / 2, 200_001)
    h = np.ones_like(f)
    roll = f > (1 - beta) / 2
    h[roll] = np.cos(np.pi / (2 * beta) * (f[roll] - (1 - beta) / 2))
    g = np.array([np.trapezoid(2 * h * np.cos(2 * np.pi * f * x), f) for x in t])
    return g / np.sqrt(np.sum(g**2))


# beta=0.25, sps=4 and beta=0.5, sps=4 put samples exactly on the t = T/(4 beta) singularity.
@pytest.mark.parametrize("beta", [0.2, 0.25, 0.35, 0.5, 1.0])
def test_rrc_matches_its_spectrum(beta):
    g = filters.rrc_taps(beta, sps=4, span=10)
    assert len(g) == 41
    np.testing.assert_allclose(g, rrc_from_spectrum(beta, 4, 10), atol=1e-8)


@pytest.mark.parametrize("beta", [0.0, 0.25, 0.35, 1.0])
@pytest.mark.parametrize("sps", [2, 4, 5, 8])
def test_rrc_unit_energy_and_symmetry(beta, sps):
    g = filters.rrc_taps(beta, sps, span=10)
    assert np.all(np.isfinite(g))
    assert np.sum(g**2) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(g, g[::-1], atol=1e-12)


def test_rrc_pair_has_little_isi():
    g = filters.rrc_taps(0.35, sps=4, span=10)
    pulse = np.convolve(g, g)
    centre = len(g) - 1
    at_symbols = pulse[centre % 4 :: 4]
    assert pulse[centre] == pytest.approx(1.0)
    isi = np.sum(at_symbols**2) - pulse[centre] ** 2
    assert 10 * np.log10(isi) < -40


@pytest.mark.parametrize("bad", [dict(beta=1.1), dict(beta=-0.1), dict(sps=0), dict(span=0)])
def test_rrc_rejects_bad_arguments(bad):
    with pytest.raises(ValueError):
        filters.rrc_taps(**{"beta": 0.35, "sps": 4, "span": 10, **bad})


def test_rrc_rejects_odd_span_times_sps():
    with pytest.raises(ValueError, match="even"):
        filters.rrc_taps(0.35, sps=5, span=3)


@pytest.mark.parametrize("num_taps", [31, 101, 257])
def test_lowpass_matches_scipy(num_taps):
    ours = filters.lowpass_taps(5e3, 48e3, num_taps)
    np.testing.assert_allclose(ours, ss.firwin(num_taps, 5e3, fs=48e3), atol=1e-14)


@pytest.mark.parametrize("cutoff,num_taps", [(0, 31), (24e3, 31), (5e3, 30)])
def test_lowpass_rejects_bad_arguments(cutoff, num_taps):
    with pytest.raises(ValueError):
        filters.lowpass_taps(cutoff, 48e3, num_taps)


def test_filter_output_is_aligned_with_input():
    x = np.zeros(200, complex)
    x[70] = 1j
    y = filters.fir_filter(x, filters.lowpass_taps(5e3, 48e3, 31))
    assert len(y) == len(x)
    assert np.argmax(np.abs(y)) == 70


@pytest.mark.parametrize("n", [10, 31, 5000])
def test_filter_matches_scipy(n):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    taps = filters.lowpass_taps(5e3, 48e3, 31)
    expected = ss.convolve(x, taps, method="direct")[15 : 15 + n]
    np.testing.assert_allclose(filters.fir_filter(x, taps), expected, atol=1e-13)


def test_filter_rejects_even_length_taps():
    with pytest.raises(ValueError, match="odd"):
        filters.fir_filter(np.ones(10), np.ones(4))
