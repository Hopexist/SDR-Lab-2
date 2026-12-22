import numpy as np
import pytest

from sdrsim import channel
from sdrsim.digital import qpsk, sync
from sdrsim.filters import rrc_taps
from sdrsim.signal import noise_variance

SPS = 4
BETA = 0.35
TAPS = rrc_taps(BETA, SPS, 10)
START = (len(TAPS) - 1) // 2


def random_symbols(n, seed=0):
    return qpsk.map_bits(np.random.default_rng(seed).integers(0, 2, 2 * n))


def test_loop_gains_hand_value():
    # theta = 0.01 / (0.5 + 0.5) = 0.01 at damping 0.5; d = 1 + 0.01 + 0.0001.
    kp, ki = sync.loop_gains(0.01, damping=0.5, detector_gain=2.0)
    assert kp == pytest.approx(0.02 / 1.0101 / 2)
    assert ki == pytest.approx(0.0004 / 1.0101 / 2)


@pytest.mark.parametrize("offset", [-0.06, -0.001, 0.0, 0.0123, 0.06])
@pytest.mark.parametrize("esn0_db", [5.0, 60.0])
def test_frequency_estimate(offset, esn0_db):
    """Offsets are in cycles per symbol. The loops can pull in what is left, below about 1e-3."""
    x = channel.frequency_offset(qpsk.shape(random_symbols(8000), SPS, TAPS), offset, SPS)
    x = channel.awgn(x, noise_variance(esn0_db), np.random.default_rng(1))
    got = sync.estimate_frequency(qpsk.matched_filter(x, TAPS), fs=SPS, max_offset=0.125)
    assert got == pytest.approx(offset, abs=2e-5)


def test_gardner_gain_matches_the_measured_slope():
    y = qpsk.matched_filter(qpsk.shape(random_symbols(200_000), SPS, TAPS), TAPS)
    tau = 0.02  # symbol periods
    slope = []
    for t in (tau, -tau):
        late = channel.delay(y, -t * SPS)  # the sample at n now shows the signal at n + t
        now = late[START + SPS :: SPS]
        before = late[START::SPS][: len(now)]
        middle = late[START + SPS // 2 :: SPS][: len(now)]
        slope.append(np.mean(sync.gardner_error(before, middle, now)))
    assert (slope[0] - slope[1]) / (2 * tau) == pytest.approx(sync.gardner_gain(BETA), rel=0.02)


@pytest.mark.parametrize("offset", [0.0, 0.7, 2.0, 3.3])
def test_timing_loop_locks_from_any_offset(offset):
    """2.0 samples is half a symbol, where the detector reads zero and the loop starts slowest."""
    symbols = random_symbols(4000)
    y = qpsk.matched_filter(channel.delay(qpsk.shape(symbols, SPS, TAPS), offset), TAPS)
    got, positions = sync.recover_timing(y, SPS, BETA, bandwidth=0.01)
    settled = slice(1500, 3500)
    error = (positions[settled] - START - offset) / SPS
    error -= np.round(error)
    assert abs(np.mean(error)) < 0.01
    assert np.std(error) < 0.02
    assert np.max(np.abs(np.abs(got[settled]) - 1)) < 0.2


def test_timing_loop_tracks_a_clock_error():
    """At 100 ppm the instants slip by 2 symbols over this run; the integral path must follow."""
    symbols = random_symbols(20_000)
    ppm = 100
    y = qpsk.matched_filter(qpsk.shape(symbols, SPS, TAPS), TAPS)
    n = np.arange(int(len(y) / (1 + ppm * 1e-6)) - 1) * (1 + ppm * 1e-6)
    drifting = np.interp(n, np.arange(len(y)), y.real) + 1j * np.interp(
        n, np.arange(len(y)), y.imag
    )
    _, positions = sync.recover_timing(drifting, SPS, BETA, bandwidth=0.01)
    rate = np.polyfit(np.arange(15_000), positions[3000:18_000], 1)[0]
    assert (SPS / rate - 1) * 1e6 == pytest.approx(ppm, abs=5)


@pytest.mark.parametrize("degrees", [0, 30, 100, 200, 300])
@pytest.mark.parametrize("offset", [0.0, 5e-4])
def test_carrier_loop_locks_up_to_a_quarter_turn(degrees, offset):
    symbols = random_symbols(4000)
    x = channel.frequency_offset(symbols, offset, 1.0) * np.exp(1j * np.radians(degrees))
    got, _ = sync.recover_carrier(x, bandwidth=0.01)
    rotation = got[2000:] / symbols[2000:]
    turns = np.round(np.angle(rotation[0]) / (np.pi / 2))
    np.testing.assert_allclose(rotation, 1j**turns, atol=0.01)


def test_carrier_jitter_matches_the_loop_bandwidth():
    """Linear theory: phase variance = Bn T N0 / Es at high SNR. This checks the loop gains."""
    symbols = random_symbols(200_000)
    n0, bandwidth = noise_variance(20.0), 0.01
    x = channel.awgn(symbols, n0, np.random.default_rng(1))
    _, phase = sync.recover_carrier(x, bandwidth)
    # About 200,000 * 0.02 = 4000 independent values, so 10% is over 4 standard errors.
    assert np.var(phase[2000:]) == pytest.approx(bandwidth * n0, rel=0.1)


def test_pn_sequence_is_maximal_length():
    bits = sync.pn_bits(7, 254)
    np.testing.assert_array_equal(bits[:127], bits[127:])
    levels = 1 - 2 * bits[:127]
    circular = [np.dot(levels, np.roll(levels, k)) for k in range(127)]
    assert circular[0] == 127
    assert set(circular[1:]) == {-1}


@pytest.mark.parametrize("quarter_turns", range(4))
def test_frame_sync_finds_start_and_rotation(quarter_turns):
    preamble = qpsk.map_bits(sync.pn_bits(7, 128))
    stream = np.concatenate([random_symbols(300), preamble, random_symbols(2000, seed=1)])
    received = channel.awgn(
        stream * 1j**quarter_turns, noise_variance(3.0), np.random.default_rng(2)
    )
    start, turns = sync.find_frame(received, preamble)
    assert (start, turns) == (300, quarter_turns)
