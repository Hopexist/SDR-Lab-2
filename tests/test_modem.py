import numpy as np
import pytest

from sdrsim import ber, channel, theory
from sdrsim.digital import sync
from sdrsim.digital.modem import Modem
from sdrsim.signal import noise_variance


def test_noiseless_frames_survive_random_offsets():
    modem = Modem()
    rng = np.random.default_rng(0)
    for _ in range(20):
        bits = rng.integers(0, 2, 2000)
        x = channel.delay(modem.transmit(bits), rng.uniform(0, 8))
        x = channel.frequency_offset(x, rng.uniform(-0.05, 0.05), modem.sps)
        x = channel.phase_offset(x, rng.uniform(-np.pi, np.pi))
        result = modem.receive(x, len(bits))
        np.testing.assert_array_equal(result.bits, bits)


def test_a_missing_frame_does_not_crash():
    noise = channel.awgn(np.zeros(8000), 1.0, np.random.default_rng(0))
    assert len(Modem().receive(noise, 5000).bits) <= 5000


def test_receiver_recovers_the_injected_frequency():
    modem = Modem()
    bits = np.random.default_rng(1).integers(0, 2, 10_000)
    x = channel.frequency_offset(modem.transmit(bits), 0.03, modem.sps)
    x = channel.awgn(x, noise_variance(10.0), np.random.default_rng(2))
    assert modem.receive(x, len(bits)).frequency == pytest.approx(0.03, abs=2e-5)


def test_ideal_waveform_link_is_on_theory():
    """Pulse shaping and matched filtering must not change the Phase 1 curve."""
    db = np.arange(2.0, 7.0)
    points = ber.sweep(
        ber.qpsk_waveform_link(), db, seed=1, target_errors=1_000_000, max_bits=400_000
    )
    expected = theory.ber_qpsk_awgn(db)
    errors = np.array([p.errors for p in points])
    z = (errors - 400_000 * expected) / np.sqrt(400_000 * expected * (1 - expected))
    assert np.sum(z**2) < 20.5  # chi-squared, 5 degrees of freedom, 0.1% level


@pytest.mark.slow
def test_full_receiver_loses_less_than_half_a_db():
    (point,) = ber.sweep(
        ber.qpsk_modem_link(), [7.0], seed=1, target_errors=1_000_000, max_bits=1_000_000,
        block_bits=20_000,
    )  # fmt: skip
    needed = theory.ebn0_db_qpsk(point.ber)
    assert -0.1 < 7.0 - needed < 0.5


@pytest.mark.parametrize("gain", [1e-3, 0.1, 3.0, 100.0])
def test_receiver_does_not_depend_on_the_signal_level(gain):
    modem = Modem()
    bits = np.random.default_rng(3).integers(0, 2, 4000)
    x = channel.awgn(modem.transmit(bits), noise_variance(8.0), np.random.default_rng(4))
    expected, got = modem.receive(x, len(bits)), modem.receive(gain * x, len(bits))
    np.testing.assert_array_equal(got.bits, expected.bits)
    np.testing.assert_allclose(got.corrected, expected.corrected, atol=1e-6)


@pytest.mark.parametrize("esn0_db", [3.0, 10.0, 60.0])
def test_level_estimate_is_not_fooled_by_noise(esn0_db):
    modem = Modem()
    bits = np.random.default_rng(5).integers(0, 2, 20_000)
    x = channel.awgn(modem.transmit(bits), noise_variance(esn0_db), np.random.default_rng(6))
    level = sync.estimate_level(5 * x, modem.sps, modem.beta, modem.max_frequency)
    assert level == pytest.approx(5.0, rel=0.02)


def test_silence_does_not_crash():
    assert len(Modem().receive(np.zeros(8000), 100).bits) <= 100


@pytest.mark.parametrize("esn0_db", [6.0, 15.0])
def test_quiet_space_around_the_frame_does_not_bias_the_level(esn0_db):
    """The frame fills about 10% of the capture, and the noise all of it."""
    modem = Modem()
    bits = np.random.default_rng(7).integers(0, 2, 4000)
    frame = modem.transmit(bits)
    x = np.concatenate([np.zeros(5 * len(frame)), frame, np.zeros(4 * len(frame))])
    x = channel.awgn(x, noise_variance(esn0_db), np.random.default_rng(8))
    level = sync.estimate_level(x, modem.sps, modem.beta, modem.max_frequency)
    assert level == pytest.approx(1.0, rel=0.05)
