"""BER of each impairment on its own against theory, then the full receiver with all of them."""

import numpy as np
import pytest
from scipy.stats import chi2

from sdrsim import ber, channel, theory
from sdrsim.digital import qpsk
from sdrsim.digital.sync import recover_carrier
from sdrsim.signal import ebn0_to_esn0_db, noise_variance

BITS = 1_000_000


def check(link, expected_of, db):
    """Pooled chi-squared test at the 0.1% level, with a fixed bit count per point."""
    points = ber.sweep(link, db, seed=1, target_errors=BITS + 1, max_bits=BITS, block_bits=100_000)
    expected = expected_of(db)
    errors = np.array([p.errors for p in points])
    z = (errors - BITS * expected) / np.sqrt(BITS * expected * (1 - expected))
    assert np.sum(z**2) < chi2.ppf(0.999, len(db)), f"z-scores {np.round(z, 2)}"


@pytest.mark.parametrize("k", [0.0, 4.0])
def test_fading(k):
    check(ber.qpsk_fading_link(k), lambda db: theory.ber_qpsk_rician(db, k), np.array([0.0, 5, 10]))


@pytest.mark.parametrize("taps", [[1.0, 0.4], [1.0, 0.3j, -0.2], [1.0, 0.6, 0.5]])
def test_multipath(taps):
    check(
        ber.qpsk_multipath_link(taps),
        lambda db: theory.ber_qpsk_multipath(db, taps),
        np.array([0.0, 4, 8]),
    )


@pytest.mark.parametrize("bits", [4, 6])
def test_adc(bits):
    link = ber.qpsk_waveform_link(after_noise=lambda x, rng: channel.adc(x, bits))
    check(link, lambda db: theory.ber_qpsk_adc(db, bits, sps=4), np.array([3.0, 5, 7]))


@pytest.mark.parametrize("bandwidth,linewidth", [(0.02, 0.0), (0.01, 1e-5), (0.04, 1e-4)])
def test_carrier_loop_with_phase_noise(bandwidth, linewidth):
    """Linear loop theory is approximate, so this allows 5% on top of the statistics."""
    (point,) = ber.sweep(
        ber.qpsk_carrier_loop_link(bandwidth, linewidth), [7.0], seed=1,
        target_errors=10**9, max_bits=2_000_000,
    )  # fmt: skip
    variance = theory.carrier_jitter(7.0, bandwidth, linewidth)
    expected = float(theory.ber_qpsk_phase_jitter(7.0, variance))
    allowed = 0.05 * expected + 4 * np.sqrt(expected / point.bits)
    assert point.ber == pytest.approx(expected, abs=allowed)


def realistic_front_end():
    return {
        "before_noise": channel.Channel(
            [
                lambda x, rng: channel.clock_offset(x, 50),
                lambda x, rng: channel.phase_noise(x, 1e-5, 4, rng),
            ]
        ),
        "after_noise": channel.Channel(
            [
                lambda x, rng: channel.iq_imbalance(x, 0.5, 3.0),
                lambda x, rng: channel.dc_offset(x, 0.02),
                lambda x, rng: channel.adc(x, 6),
            ]
        ),
    }


def test_full_receiver_survives_everything_without_noise():
    link = ber.qpsk_modem_link(**realistic_front_end())
    (point,) = ber.sweep(link, [60.0], seed=1, max_bits=100_000, block_bits=10_000)
    assert (point.errors, point.bits) == (0, 100_000)


@pytest.mark.slow
def test_full_receiver_with_everything_loses_less_than_one_db():
    link = ber.qpsk_modem_link(**realistic_front_end())
    (point,) = ber.sweep(link, [7.0], seed=1, target_errors=10**9, max_bits=1_000_000,
                         block_bits=20_000)  # fmt: skip
    assert 0 < 7.0 - theory.ebn0_db_qpsk(point.ber) < 1.0


@pytest.mark.parametrize("bandwidth", [0.005, 0.02])
def test_carrier_loop_phase_error_variance(bandwidth):
    """Compare the loop's phase with the true one, at an SNR where linear theory should hold."""
    n, linewidth, ebn0_db = 200_000, 1e-5, 20.0
    symbols = qpsk.map_bits(np.random.default_rng(0).integers(0, 2, 2 * n))
    rng = np.random.default_rng(1)
    walked = channel.phase_noise(symbols, linewidth, 1.0, rng)
    true_phase = np.unwrap(np.angle(walked / symbols))
    x = channel.awgn(walked, noise_variance(ebn0_to_esn0_db(ebn0_db, 2)), rng)
    _, phase = recover_carrier(x, bandwidth)
    expected = theory.carrier_jitter(ebn0_db, bandwidth, linewidth)
    noise_only = theory.carrier_jitter(ebn0_db, bandwidth)
    assert expected > 1.4 * noise_only  # so that both terms are really tested
    # About 2 Bn T n independent values; four standard errors, plus 3% for the discrete loop.
    allowed = 4 * np.sqrt(2 / (2 * bandwidth * n)) + 0.03
    assert np.var((phase - true_phase)[5000:]) == pytest.approx(expected, rel=allowed)
