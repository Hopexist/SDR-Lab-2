import numpy as np
import pytest
from scipy.stats import binomtest, chi2

from sdrsim import ber, theory


def coin_link(p):
    """A fake link whose true BER is p at every Eb/N0."""
    return lambda ebn0_db, n_bits, rng: int(rng.binomial(n_bits, p))


@pytest.mark.parametrize("errors,bits", [(0, 1000), (1, 1000), (100, 12345), (1000, 1000)])
def test_wilson_matches_scipy(errors, bits):
    expected = binomtest(errors, bits).proportion_ci(0.95, method="wilson")
    got = ber.wilson_interval(errors, bits)
    np.testing.assert_allclose(got, (expected.low, expected.high), atol=1e-12)


def test_wilson_covers_the_truth_about_95_percent_of_the_time():
    rng = np.random.default_rng(5)
    hits = 0
    for errors in rng.binomial(20_000, 5e-3, 4000):
        low, high = ber.wilson_interval(int(errors), 20_000)
        hits += low <= 5e-3 <= high
    assert hits / 4000 == pytest.approx(0.95, abs=0.015)


def test_wilson_rejects_impossible_counts():
    for errors, bits in [(-1, 10), (11, 10), (0, 0)]:
        with pytest.raises(ValueError):
            ber.wilson_interval(errors, bits)


def test_stops_at_target_errors():
    (point,) = ber.sweep(coin_link(0.01), [0.0], seed=1, target_errors=100, block_bits=1000)
    assert 100 <= point.errors < 150
    assert point.bits % 1000 == 0


def test_stops_at_exactly_max_bits():
    (point,) = ber.sweep(coin_link(0.0), [0.0], seed=1, max_bits=2500, block_bits=1000)
    assert (point.errors, point.bits, point.ber) == (0, 2500, 0.0)
    assert point.interval[0] == 0.0
    assert point.interval[1] > 0


def test_a_point_does_not_depend_on_the_other_points():
    link = coin_link(0.01)
    alone = ber.sweep(link, [4.0], seed=7)
    among = ber.sweep(link, [-2.5, 0.0, 4.0, 8.0], seed=7)
    assert alone[0] == among[2]
    assert ber.sweep(link, [4.0], seed=8) != alone


def test_sweep_rejects_bad_stop_rules():
    for bad in [dict(target_errors=0), dict(max_bits=0), dict(block_bits=0)]:
        with pytest.raises(ValueError):
            ber.sweep(coin_link(0.1), [0.0], seed=1, **bad)


def assert_on_theory(points, expected):
    """One pooled chi-squared test over the whole curve, at the 0.1% level.

    Needs a fixed bit count per point, so that the error counts are binomial.
    """
    bits = np.array([p.bits for p in points])
    errors = np.array([p.errors for p in points])
    assert len(set(bits)) == 1
    assert np.all(expected * bits > 20), "too few expected errors for the normal approximation"
    z = (errors - bits * expected) / np.sqrt(bits * expected * (1 - expected))
    assert np.sum(z**2) < chi2.ppf(0.999, len(points)), f"z-scores {np.round(z, 2)}"


def fixed(n_bits):
    return dict(target_errors=n_bits + 1, max_bits=n_bits)


def test_qpsk_curve_is_on_theory():
    db = np.arange(0.0, 7.0)
    points = ber.sweep(ber.qpsk_symbol_link(), db, seed=1, **fixed(400_000))
    assert_on_theory(points, theory.ber_qpsk_awgn(db))


@pytest.mark.slow
@pytest.mark.parametrize("degrees", [0, 10, 20])
def test_qpsk_curves_are_on_theory_from_0_to_10_db(degrees):
    phase = np.radians(degrees)
    db = np.arange(0.0, 11.0)
    points = ber.sweep(ber.qpsk_symbol_link(phase), db, seed=1, **fixed(10_000_000))
    assert_on_theory(points, theory.ber_qpsk_phase_error(db, phase))


def test_the_check_would_notice_a_quarter_db_noise_error():
    """Guard on the test itself: a 0.25 dB scaling mistake must not pass."""
    db = np.arange(0.0, 7.0)
    points = ber.sweep(ber.qpsk_symbol_link(), db, seed=1, **fixed(400_000))
    with pytest.raises(AssertionError, match="z-scores"):
        assert_on_theory(points, theory.ber_qpsk_awgn(db + 0.25))
