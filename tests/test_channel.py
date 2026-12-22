import numpy as np
import pytest
from scipy.special import j0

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


def test_phase5_impairments_are_identity_when_off():
    rng = np.random.default_rng(0)
    x = np.exp(1j * np.arange(200.0))
    np.testing.assert_array_equal(channel.multipath(x, [1.0]), x)
    np.testing.assert_allclose(channel.clock_offset(x, 0.0), x, atol=1e-12)
    np.testing.assert_array_equal(channel.phase_noise(x, 0.0, 1.0, rng), x)
    np.testing.assert_allclose(channel.iq_imbalance(x, 0.0, 0.0), x, atol=1e-15)
    np.testing.assert_array_equal(channel.dc_offset(x, 0.0), x)
    np.testing.assert_array_equal(channel.Channel([])(x, rng), x)
    # An ADC is never off, but with many bits it comes close.
    np.testing.assert_allclose(channel.quantize(x, 24, 1.5), x, atol=1e-6)


@pytest.mark.parametrize("k", [0.0, 1.0, 10.0])
def test_fading_gains_have_unit_power_and_the_right_k(k):
    h = channel.fading_gains(1_000_000, k, np.random.default_rng(1))
    assert power(h) == pytest.approx(1.0, abs=0.005)
    direct = np.abs(np.mean(h)) ** 2
    assert direct == pytest.approx(k / (k + 1), abs=0.005)


def test_rayleigh_envelope_has_the_right_deep_fades():
    h = channel.fading_gains(1_000_000, 0.0, np.random.default_rng(2))
    # |h|^2 is exponential: P(20 dB below the mean) = 1 - e^-0.01. Five standard errors.
    p = 1 - np.exp(-0.01)
    assert np.mean(np.abs(h) ** 2 < 0.01) == pytest.approx(p, abs=5 * np.sqrt(p / 1e6))


def test_multipath_hand_values():
    x = np.array([1, 0, 0, 2, 0], complex)
    np.testing.assert_allclose(channel.multipath(x, [1, 0.5j], spacing=2), [1, 0, 0.5j, 2, 0])


def test_clock_offset_stretches_a_tone():
    n = np.arange(20_000)
    y = channel.clock_offset(np.exp(2j * np.pi * 0.1 * n), ppm=200)
    expected = np.exp(2j * np.pi * 0.1 * n * (1 + 200e-6))[: len(y)]
    assert len(y) == pytest.approx(20_000 / (1 + 200e-6), abs=1)
    assert np.max(np.abs(y - expected)[20:-20]) < 2e-3


def test_phase_noise_is_a_random_walk_of_the_right_speed():
    linewidth, fs = 10.0, 1e4
    y = channel.phase_noise(np.ones(200_001), linewidth, fs, np.random.default_rng(3))
    steps = np.angle(y[1:] * np.conj(y[:-1]))
    # Relative standard error sqrt(2 / 200,000) = 0.3%.
    assert np.var(steps) == pytest.approx(2 * np.pi * linewidth / fs, rel=0.016)
    np.testing.assert_allclose(np.abs(y), 1.0)


def lines(x):
    return np.abs(np.fft.fft(x) / len(x)) ** 2


def test_iq_imbalance_creates_the_predicted_image():
    n = np.arange(1000)
    s = lines(channel.iq_imbalance(np.exp(2j * np.pi * 0.05 * n), gain_db=1.0, phase_deg=5.0))
    got = to_db(s[50] / s[-50])
    # Rejection = (1 + 2 g cos phi + g^2) / (1 - 2 g cos phi + g^2).
    g, c = 10 ** (1 / 20), np.cos(np.radians(5.0))
    assert got == pytest.approx(10 * np.log10((1 + 2 * g * c + g**2) / (1 - 2 * g * c + g**2)))
    assert got == pytest.approx(22.8, abs=0.1)


def test_dc_offset_leaks_a_carrier():
    x = channel.dc_offset(np.exp(2j * np.pi * 0.05 * np.arange(1000)), 0.03 + 0.04j)
    assert to_db(lines(x)[0]) == pytest.approx(to_db(0.05**2))


def test_quantizer_hand_values():
    # 2 bits over +-1: levels at +-0.25 and +-0.75, and clipping beyond.
    x = np.array([0.1 - 0.1j, 0.6 + 0.4j, 3 - 3j])
    np.testing.assert_allclose(
        channel.quantize(x, 2, 1.0), [0.25 - 0.25j, 0.75 + 0.25j, 0.75 - 0.75j]
    )
    assert len(np.unique(channel.quantize(np.linspace(-2, 2, 999), 3, 1.0).real)) == 8


@pytest.mark.parametrize("bits", [6, 8, 12])
@pytest.mark.parametrize("backoff_db", [0.0, 12.0])
def test_sqnr_of_a_sine_matches_the_formula(bits, backoff_db):
    """The textbook 6.02 N + 1.76 dB - backoff, times an exact correction for a sine.

    The squared rounding error is step^2/12 plus a cosine series in the input. Averaging that over
    a sine of amplitude A gives Bessel functions of 2 pi n A / step. They matter when the sine
    spans few steps: 0.6 dB for 6 bits at 12 dB backoff.
    """
    amplitude = 10 ** (-backoff_db / 20)
    # An irrational frequency visits all phases evenly.
    x = amplitude * np.exp(2j * np.pi * 0.01 * np.sqrt(2) * np.arange(100_000))
    noise = channel.quantize(x, bits, 1.0) - x
    n = np.arange(1, 2000)
    steps = amplitude * 2 ** (bits - 1)
    correction = 1 + 12 / np.pi**2 * np.sum(j0(2 * np.pi * n * steps) / n**2)
    expected = 6.0206 * bits + 1.761 - backoff_db - to_db(correction)
    assert to_db(power(x) / power(noise)) == pytest.approx(expected, abs=0.05)


def test_adc_scales_its_range_to_the_signal():
    x = np.random.default_rng(4).standard_normal(5000) * (1 + 0j)
    np.testing.assert_allclose(channel.adc(100 * x, 4), 100 * channel.adc(x, 4))


def test_channel_applies_stages_in_order():
    chain = channel.Channel(
        [lambda x, rng: channel.dc_offset(x, 1.0), lambda x, rng: channel.phase_offset(x, np.pi)]
    )
    np.testing.assert_allclose(chain(np.zeros(2), np.random.default_rng(0)), [-1, -1])


def test_bad_impairment_arguments():
    rng = np.random.default_rng(0)
    for call in (
        lambda: channel.fading_gains(5, -1.0, rng),
        lambda: channel.phase_noise(np.ones(5), -1.0, 1.0, rng),
        lambda: channel.quantize(np.ones(5), 0, 1.0),
        lambda: channel.quantize(np.ones(5), 4, 0.0),
    ):
        with pytest.raises(ValueError):
            call()


def test_iq_imbalance_hand_values():
    # Q' = g (Q cos phi + I sin phi) with g = 2 (6.0206 dB) and phi = 30 degrees; I is untouched.
    y = channel.iq_imbalance(np.array([1, 1j]), gain_db=20 * np.log10(2), phase_deg=30.0)
    np.testing.assert_allclose(y, [1 + 1j, 1j * np.sqrt(3)], atol=1e-12)


def test_an_echo_later_than_the_signal_is_dropped():
    x = np.ones(10, complex)
    np.testing.assert_array_equal(channel.multipath(x, [1, 0.5], spacing=12), x)
