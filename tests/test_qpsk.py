import numpy as np
import pytest

from sdrsim.digital import qpsk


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
