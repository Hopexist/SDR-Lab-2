import numpy as np
import pytest
from scipy.special import erfc, jv

from sdrsim import channel, theory
from sdrsim.analog import fm
from sdrsim.filters import fir_filter, lowpass_taps
from sdrsim.signal import analog_noise_variance, output_snr_db, power
from sdrsim.spectrum import welch

FS = 480e3
W = 15e3
AUDIO = lowpass_taps(W, FS, 1001)
TRIM = 1200  # longer than the transients of both filters


def tone(n, hz=1500.0):
    return np.cos(2 * np.pi * hz / FS * np.arange(n))


def if_taps(deviation):
    return lowpass_taps(fm.carson_bandwidth(deviation, W) / 2, FS, 513)


def test_modulator_hand_values():
    # Full scale at a deviation of fs/4 turns the phase by 90 degrees per sample.
    x = fm.modulate(np.array([1.0, 1.0, -1.0, 0.0]), deviation=FS / 4, fs=FS)
    np.testing.assert_allclose(x, [1j, -1, 1j, 1j], atol=1e-12)


def test_envelope_is_constant():
    np.testing.assert_allclose(np.abs(fm.modulate(tone(5000), 75e3, FS)), 1.0)


def test_carson_hand_value():
    assert fm.carson_bandwidth(75e3, 15e3) == 180e3


@pytest.mark.parametrize("beta", [0.5, 2.4048, 5.0])
def test_tone_sidebands_are_bessel_functions(beta):
    """A tone gives lines at multiples of its frequency with amplitudes J_n(beta).

    2.4048 is the first zero of J_0, where the carrier vanishes.
    """
    n, k = 4800, 15  # the tone is exactly 15 cycles, 1500 Hz
    lines = np.fft.fft(fm.modulate(tone(n), beta * 1500.0, FS)) / n
    got = np.abs([lines[i * k] for i in range(-8, 9)])
    # The running sum approximates an integral; the error is about (1/2)(pi hz/fs)^2 = 5e-5.
    np.testing.assert_allclose(got, np.abs(jv(np.arange(-8, 9), beta)), atol=2e-4)


@pytest.mark.parametrize("deviation", [15e3, 30e3, 75e3])
def test_carson_band_holds_99_percent_of_the_power(deviation):
    # A tone at the band edge is the widest case.
    f, p = welch(fm.modulate(tone(96_000, W), deviation, FS), FS, 4800)
    inside = np.abs(f) <= fm.carson_bandwidth(deviation, W) / 2 + 200  # plus the window's width
    assert np.sum(p[inside]) / np.sum(p) > 0.99


def test_discriminator_inverts_the_modulator_exactly():
    m = 0.9 * np.random.default_rng(0).uniform(-1, 1, 1000)
    x = channel.phase_offset(fm.modulate(m, 75e3, FS), 1.0)
    np.testing.assert_allclose(fm.discriminate(x, 75e3, FS)[1:], m[1:], atol=1e-12)


def test_frequency_offset_becomes_a_dc_offset():
    x = channel.frequency_offset(fm.modulate(np.zeros(100), 75e3, FS), 7.5e3, FS)
    np.testing.assert_allclose(fm.discriminate(x, 75e3, FS)[1:], 0.1, atol=1e-12)


@pytest.mark.parametrize("deviation", [30e3, 75e3])
def test_noiseless_receiver_distortion_is_low(deviation):
    m = tone(48_000)
    y = fm.demodulate(fm.modulate(m, deviation, FS), deviation, FS, if_taps(deviation), AUDIO)
    assert output_snr_db(y[TRIM:-TRIM], m[TRIM:-TRIM]) > 60


def test_bad_arguments():
    with pytest.raises(ValueError, match="message"):
        fm.modulate(np.array([0.0, 1.5]), 75e3, FS)
    for deviation in (0.0, FS / 2):
        with pytest.raises(ValueError, match="deviation"):
            fm.modulate(np.zeros(3), deviation, FS)


def test_emphasis_pair_is_transparent():
    m = np.random.default_rng(1).uniform(-1, 1, 5000)
    np.testing.assert_allclose(fm.deemphasize(fm.preemphasize(m, FS), FS), m, atol=1e-10)


def test_deemphasis_response_is_a_75_us_lowpass():
    n = 48_000
    for hz in (100.0, 2122.0, 15_000.0):
        y = fm.deemphasize(tone(n, hz), FS)[n // 2 :]
        expected = 1 / (1 + (2 * np.pi * hz * 75e-6) ** 2)
        assert power(y) / 0.5 == pytest.approx(expected, rel=0.01)


N = 1_000_000
# Discriminator noise power grows as f^2, so the message band holds 5/9 as many independent
# values as flat noise would. Five standard errors is about 0.16 dB.
TOLERANCE = 5 * 4.34 * np.sqrt(2 / (5 / 9 * N * 2 * W / FS))


def audio_filter_offset_db():
    """How much less f^2 noise the real audio filter passes than an ideal one cut off at W."""
    n = 1 << 16
    f = np.fft.fftfreq(n, 1 / FS)
    response = np.abs(np.fft.fft(AUDIO, n)) ** 2
    return 10 * np.log10(np.sum(f[np.abs(f) <= W] ** 2) / np.sum(response * f**2))


def receive(m, deviation, gamma_db, seed):
    x = fm.modulate(m, deviation, FS)
    noisy = channel.awgn(
        x, analog_noise_variance(gamma_db, 1.0, FS, W), np.random.default_rng(seed)
    )
    return fm.demodulate(noisy, deviation, FS, if_taps(deviation), AUDIO)


@pytest.mark.parametrize("beta", [2.0, 5.0])
def test_output_snr_above_threshold_is_on_theory(beta):
    m = tone(N)
    y = receive(m, beta * W, 30.0, seed=1)
    expected = theory.snr_fm(30.0, beta, message_power=0.5) + audio_filter_offset_db()
    assert output_snr_db(y[TRIM:-TRIM], m[TRIM:-TRIM]) == pytest.approx(expected, abs=TOLERANCE)


def test_deemphasis_gain_is_on_theory():
    """The tone itself loses 1/(1 + (f/f1)^2), which pre-emphasis would have restored."""
    m = tone(N)
    y = receive(m, 75e3, 30.0, seed=2)
    inner = slice(TRIM, -TRIM)
    # De-emphasis also delays the tone, so compare with an equally delayed message.
    after = output_snr_db(fm.deemphasize(y, FS)[inner], fm.deemphasize(m, FS)[inner])
    gain = after - output_snr_db(y[inner], m[inner])
    tone_loss = 10 * np.log10(1 + (2 * np.pi * 1500 * 75e-6) ** 2)
    assert gain + tone_loss == pytest.approx(theory.deemphasis_gain_db(W), abs=TOLERANCE)


def test_leaving_out_the_if_filter_raises_the_threshold():
    m = tone(N)
    inner = slice(TRIM, -TRIM)
    x = channel.awgn(
        fm.modulate(m, 75e3, FS), analog_noise_variance(20.0, 1.0, FS, W), np.random.default_rng(3)
    )
    with_if = fm.demodulate(x, 75e3, FS, if_taps(75e3), AUDIO)
    without = fir_filter(fm.discriminate(x, 75e3, FS), AUDIO)
    assert output_snr_db(with_if[inner], m[inner]) - output_snr_db(without[inner], m[inner]) > 6


def test_click_rate_matches_rice():
    """A click is the noisy phasor crossing the negative real axis: R = r erfc(sqrt(CNR)).

    The phasor moves fast when it passes near zero, so this needs about 20 samples per cycle of
    bandwidth, and interpolation between samples, to see every crossing.
    """
    taps = lowpass_taps(12e3, FS, 513)
    n = 1 << 16
    f = np.fft.fftfreq(n, 1 / FS)
    response = np.abs(np.fft.fft(taps, n)) ** 2
    r = np.sqrt(np.sum(f**2 * response) / np.sum(response))  # rms bandwidth of the real filter
    cnr = 1.0
    variance = 1 / (cnr * np.sum(taps**2))  # so that the CNR after the filter is cnr
    x = fir_filter(channel.awgn(np.ones(N), variance, np.random.default_rng(5)), taps)
    a, b = x[:-1], x[1:]
    crossed = np.flatnonzero((a.imag < 0) != (b.imag < 0))
    a, b = a[crossed], b[crossed]
    real_at_crossing = (a.real * b.imag - b.real * a.imag) / (b.imag - a.imag)
    expected = r * erfc(np.sqrt(cnr)) * N / FS
    assert expected > 2000
    assert np.sum(real_at_crossing < 0) == pytest.approx(expected, abs=5 * np.sqrt(expected))


@pytest.mark.parametrize("cnr_db", [6.0, 8.0, 10.0])
def test_output_snr_through_the_threshold_follows_the_click_model(cnr_db):
    m = tone(N)
    beta = 5.0
    y = receive(m, beta * W, cnr_db + 10 * np.log10(2 * (beta + 1)), seed=6)
    got = output_snr_db(y[TRIM:-TRIM], m[TRIM:-TRIM])
    # The model is approximate: 1 dB, against the 12, 6 and 0.4 dB that clicks cost here.
    assert got == pytest.approx(theory.snr_fm_clicks(cnr_db, beta), abs=1.0)
