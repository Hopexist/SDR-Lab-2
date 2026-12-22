import numpy as np
import pytest

from sdrsim import channel
from sdrsim.signal import from_db, noise_variance, power, to_db


def test_awgn_power_split_and_circularity():
    n = 1_000_000
    w = channel.awgn(np.zeros(n), 0.5, np.random.default_rng(1))
    # Standard error of each variance is about 0.1-0.15%; 0.7% is about 5 standard errors.
    assert power(w) == pytest.approx(0.5, rel=0.005)
    assert np.var(w.real) == pytest.approx(0.25, rel=0.007)
    assert np.var(w.imag) == pytest.approx(0.25, rel=0.007)
    assert abs(np.mean(w.real * w.imag)) < 5 * 0.25 / np.sqrt(n)


@pytest.mark.parametrize("snr_db", [-5.0, 0.0, 10.0, 20.0])
def test_measured_snr_is_the_requested_one(snr_db):
    x = np.exp(2j * np.pi * 0.01 * np.arange(200_000))
    y = channel.awgn(x, noise_variance(snr_db), np.random.default_rng(2))
    assert to_db(power(x) / power(y - x)) == pytest.approx(snr_db, abs=0.1)


def test_awgn_is_reproducible_from_its_seed():
    x = np.ones(100)
    a, b, c = (channel.awgn(x, 1.0, np.random.default_rng(s)) for s in (3, 3, 4))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_impairments_are_identity_when_off():
    x = np.exp(1j * np.arange(50.0))
    np.testing.assert_array_equal(channel.awgn(x, 0.0, np.random.default_rng(0)), x)
    np.testing.assert_array_equal(channel.phase_offset(x, 0.0), x)
    np.testing.assert_array_equal(channel.frequency_offset(x, 0.0, 1e3), x)


def test_impairments_do_not_modify_their_input():
    x = np.ones(50, complex)
    channel.awgn(x, 1.0, np.random.default_rng(0))
    channel.phase_offset(x, 1.0)
    channel.frequency_offset(x, 10.0, 1e3)
    np.testing.assert_array_equal(x, np.ones(50))


def test_awgn_rejects_negative_variance():
    with pytest.raises(ValueError):
        channel.awgn(np.ones(3), -1.0, np.random.default_rng(0))


def test_phase_offset_rotates_counterclockwise():
    np.testing.assert_allclose(channel.phase_offset(np.array([1, 1j]), np.pi / 2), [1j, -1])


def test_frequency_offset_hand_values():
    # fs/4 advances the phase by 90 degrees per sample, starting from zero.
    y = channel.frequency_offset(np.ones(5), 250.0, 1000.0)
    np.testing.assert_allclose(y, [1, 1j, -1, -1j, 1], atol=1e-12)


def test_from_db_noise_variance_agree():
    assert noise_variance(7.0) == pytest.approx(1 / from_db(7.0))


@pytest.mark.parametrize("samples", [0.0, 0.3, 1.0, -2.75])
def test_delay_shifts_a_tone_by_a_fraction_of_a_sample(samples):
    n = np.arange(400)
    tone = np.exp(2j * np.pi * 0.1 * n)
    expected = np.exp(2j * np.pi * 0.1 * (n - samples))
    np.testing.assert_allclose(channel.delay(tone, samples), expected, atol=1e-12)


def test_whole_sample_delay_moves_an_impulse_later():
    x = np.zeros(64)
    x[10] = 1
    np.testing.assert_allclose(channel.delay(x, 3), np.roll(x, 3), atol=1e-12)
