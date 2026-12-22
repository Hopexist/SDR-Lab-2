import numpy as np
import pytest

from sdrsim import ber, channel, theory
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
