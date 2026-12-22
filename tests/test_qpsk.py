import numpy as np
import pytest

from sdrsim.digital import qpsk
from sdrsim.filters import rrc_taps


def test_map_hand_values():
    symbols = qpsk.map_bits(np.array([0, 0, 0, 1, 1, 0, 1, 1]))
    np.testing.assert_allclose(symbols * np.sqrt(2), [1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j])


def test_symbols_have_unit_energy():
    np.testing.assert_allclose(np.abs(qpsk.map_bits(np.array([0, 0, 0, 1, 1, 0, 1, 1]))), 1.0)


def test_neighbours_differ_in_one_bit():
    bits = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])  # going round the circle
    symbols = qpsk.map_bits(bits.ravel())
    np.testing.assert_allclose(np.abs(np.roll(symbols, 1) - symbols), np.sqrt(2))
    assert np.all(np.sum(np.roll(bits, 1, axis=0) != bits, axis=1) == 1)


def test_noiseless_loopback_has_no_errors():
    bits = np.random.default_rng(0).integers(0, 2, 10_000)
    np.testing.assert_array_equal(qpsk.demap(qpsk.map_bits(bits)), bits)


def test_noiseless_loopback_survives_phase_error_below_45_degrees_only():
    bits = np.random.default_rng(0).integers(0, 2, 1000)
    rotated = qpsk.map_bits(bits) * np.exp(1j * np.radians(44))
    np.testing.assert_array_equal(qpsk.demap(rotated), bits)
    rotated = qpsk.map_bits(bits) * np.exp(1j * np.radians(46))
    assert np.mean(qpsk.demap(rotated) != bits) == pytest.approx(0.5, abs=0.1)


@pytest.mark.parametrize("bad", [np.zeros(3), np.zeros((2, 2)), np.array([0, 2])])
def test_map_rejects_bad_bits(bad):
    with pytest.raises(ValueError):
        qpsk.map_bits(bad)


def test_shaped_signal_has_unit_energy_per_symbol():
    bits = np.random.default_rng(0).integers(0, 2, 20_000)
    x = qpsk.shape(qpsk.map_bits(bits), sps=4, taps=rrc_taps(0.35, 4, 10))
    # The energy fluctuates because neighbouring pulses overlap; 1% is about 3 standard errors.
    assert np.sum(np.abs(x) ** 2) / 10_000 == pytest.approx(1.0, rel=0.01)


@pytest.mark.parametrize("sps", [2, 4, 8])
def test_matched_filter_returns_the_symbols(sps):
    symbols = qpsk.map_bits(np.random.default_rng(0).integers(0, 2, 2000))
    taps = rrc_taps(0.35, sps, 10)
    y = qpsk.matched_filter(qpsk.shape(symbols, sps, taps), taps)
    start = (len(taps) - 1) // 2  # shape() puts symbol n at start + n sps
    got = y[start::sps][: len(symbols)]
    # The truncated pulse leaves about -43 dB of ISI, 0.7% rms.
    assert np.sqrt(np.mean(np.abs(got - symbols) ** 2)) < 0.01
