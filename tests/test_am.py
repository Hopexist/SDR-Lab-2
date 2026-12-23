import numpy as np
import pytest
from scipy.stats import rice

from sdrsim import channel, theory
from sdrsim.analog import am
from sdrsim.filters import fir_filter, lowpass_taps
from sdrsim.signal import analog_noise_variance, output_snr_db, power

FS = 48e3
W = 5e3
TAPS = lowpass_taps(W, FS, 301)
TRIM = len(TAPS)  # two filters in a row, each with a transient of half its length


def tone(n, hz=1500.0):
    return np.cos(2 * np.pi * hz / FS * np.arange(n))


def two_tone(n):
    return 0.5 * tone(n, 750.0) + 0.5 * tone(n, 3000.0)


def test_modulators_hand_values():
    m = np.array([1.0, 0.0, -1.0])
    np.testing.assert_allclose(am.modulate_sc(m), [1, 0, -1])
    np.testing.assert_allclose(am.modulate_lc(m, 0.5), [1.5, 1.0, 0.5])


def test_lc_power_is_carrier_plus_sidebands():
    assert power(am.modulate_lc(tone(3200), 0.8)) == pytest.approx(1 + 0.8**2 / 2)


@pytest.mark.parametrize("bad", [np.array([0.0, 1.1]), np.array([0.0, -1.1])])
def test_modulators_reject_messages_above_one(bad):
    with pytest.raises(ValueError, match="message"):
        am.modulate_sc(bad)
    with pytest.raises(ValueError, match="message"):
        am.modulate_lc(bad, 0.5)


def test_modulator_rejects_nonpositive_index():
    with pytest.raises(ValueError, match="mu"):
        am.modulate_lc(np.zeros(3), 0.0)


@pytest.mark.parametrize("message", [tone, two_tone])
@pytest.mark.parametrize("mu", [0.3, 0.8, 1.0])
def test_noiseless_recovery(message, mu):
    m = message(9600)
    inner = slice(TRIM, -TRIM)
    # The Hamming design ripples by about 0.2% in the passband, once or twice, over mu.
    np.testing.assert_allclose(am.coherent(am.modulate_sc(m), TAPS)[inner], m[inner], atol=5e-3)
    for detect in (am.coherent, am.envelope):
        y = detect(am.modulate_lc(m, mu), TAPS)[inner]
        np.testing.assert_allclose(
            am.remove_carrier(y, mu), m[inner] - np.mean(m[inner]), atol=2e-2
        )


def test_envelope_ignores_phase_and_coherent_does_not():
    m = tone(9600)
    x = am.modulate_lc(m, 0.8)
    turned = channel.phase_offset(x, np.radians(60))
    np.testing.assert_allclose(am.envelope(turned, TAPS), am.envelope(x, TAPS), atol=1e-12)
    np.testing.assert_allclose(am.coherent(turned, TAPS), 0.5 * am.coherent(x, TAPS), atol=1e-12)


def test_overmodulation_distorts_the_envelope_as_fourier_series_predicts():
    """For mu > 1 the envelope is |1 + mu cos|. Its harmonics 1 to 3 pass the filter, 4+ do not."""
    mu = 1.5
    theta = 2 * np.pi * (np.arange(100_000) + 0.5) / 100_000
    folded = np.abs(1 + mu * np.cos(theta))
    a1, a2, a3 = (2 * np.mean(folded * np.cos(k * theta)) for k in (1, 2, 3))
    expected = 10 * np.log10(a1**2 / (a2**2 + a3**2))

    m = tone(9600)
    x = am.modulate_lc(m, mu)
    inner = slice(TRIM, -TRIM)
    assert output_snr_db(am.envelope(x, TAPS)[inner], m[inner]) == pytest.approx(expected, abs=0.1)
    assert output_snr_db(am.coherent(x, TAPS)[inner], m[inner]) > 50


def measure(x, m, detect, gamma_db, seed):
    variance = analog_noise_variance(gamma_db, power(x), FS, W)
    y = detect(channel.awgn(x, variance, np.random.default_rng(seed)), TAPS)
    return output_snr_db(y[TRIM:-TRIM], m[TRIM:-TRIM])


# 400,000 samples hold about 83,000 independent noise values in the message band, so the standard
# error is 4.34 * sqrt(2 / 83,000) = 0.02 dB. 0.1 dB is five of those.
N = 400_000


@pytest.mark.parametrize("gamma_db", [10.0, 30.0])
@pytest.mark.parametrize("degrees", [0, 60])
def test_sc_output_snr_is_on_theory(gamma_db, degrees):
    m, phase = tone(N), np.radians(degrees)
    x = channel.phase_offset(am.modulate_sc(m), phase)
    got = measure(x, m, am.coherent, gamma_db, seed=1)
    assert got == pytest.approx(theory.snr_dsb_sc(gamma_db, phase), abs=0.1)


@pytest.mark.parametrize("message", [tone, two_tone])
@pytest.mark.parametrize("mu", [0.5, 1.0])
def test_lc_coherent_output_snr_is_on_theory(message, mu):
    m = message(N)
    got = measure(am.modulate_lc(m, mu), m, am.coherent, 20.0, seed=2)
    assert got == pytest.approx(theory.snr_dsb_lc(20.0, mu, power(m)), abs=0.1)


def test_envelope_matches_coherent_at_high_snr_only():
    m = tone(N)
    x = am.modulate_lc(m, 0.8)
    high = [measure(x, m, d, 30.0, seed=3) for d in (am.coherent, am.envelope)]
    low = [measure(x, m, d, 0.0, seed=3) for d in (am.coherent, am.envelope)]
    assert high[1] == pytest.approx(theory.snr_dsb_lc(30.0, 0.8, 0.5), abs=0.5)
    assert abs(high[0] - high[1]) < 0.2
    assert low[0] - low[1] > 1.0


@pytest.mark.parametrize("gamma_db", [-5.0, 5.0, 15.0])
def test_noisy_magnitude_matches_the_rice_distribution(gamma_db):
    """The magnitude of carrier plus noise is Rice distributed, so its SNR is known exactly.

    This covers the envelope detector up to its second filter, including below threshold.
    """
    mu = 0.8
    m = tone(N)
    x = am.modulate_lc(m, mu)
    variance = analog_noise_variance(gamma_db, power(x), FS, W)
    inner = slice(TRIM, -TRIM)
    runs = []
    for seed in range(8):
        noisy = channel.awgn(x, variance, np.random.default_rng(seed))
        runs.append(output_snr_db(np.abs(fir_filter(noisy, TAPS))[inner], m[inner]))

    theta = 2 * np.pi * (np.arange(4096) + 0.5) / 4096
    carrier = 1 + mu * np.cos(theta)
    sigma = np.sqrt(variance * np.sum(TAPS**2) / 2)  # per rail, after the filter
    mean = rice.mean(carrier / sigma, scale=sigma)
    signal = (2 * np.mean(mean * np.cos(theta))) ** 2 / 2
    total = np.mean(carrier**2 + 2 * sigma**2) - np.mean(mean) ** 2
    snr = signal / (total - signal)
    # Relative variance of the fitted signal power (4 / snr n) plus that of the noise power (2 / n),
    # for n independent noise values. Below 0 dB the first dominates.
    n = N * 2 * W / FS
    standard_error = 4.34 * np.sqrt((4 / snr + 2) / n / len(runs))
    assert np.mean(runs) == pytest.approx(10 * np.log10(snr), abs=4 * standard_error)
