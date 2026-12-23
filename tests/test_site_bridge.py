"""The website's bridge: its numbers must be exactly what sdrsim gives when called directly."""

import importlib.util
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from sdrsim import ber, channel
from sdrsim.digital.modem import Modem
from sdrsim.signal import ebn0_to_esn0_db, noise_variance

PATH = Path(__file__).parents[1] / "site" / "py" / "bridge.py"
spec = importlib.util.spec_from_file_location("bridge", PATH)
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)

QPSK = {"mode": "qpsk", "seed": 1, "ebn0_db": 6.0}
AM = {"mode": "am", "seed": 1, "kind": "coherent", "mu": 0.8, "tone": 1500, "gamma_db": 20}
FM = {"mode": "fm", "seed": 1, "beta": 5, "tone": 1500, "cnr_db": 20}
EVERYTHING = {
    "frequency": 0.02, "phase_deg": 40, "delay": 0.3, "linewidth": 1e-5, "clock_ppm": 50,
    "echo": 0.1, "iq_gain_db": 0.5, "iq_phase_deg": 3, "dc": 0.02, "adc_bits": 6,
}  # fmt: skip


def call(name, settings):
    return json.loads(bridge.call(name, json.dumps(settings)))


def test_qpsk_frame_matches_the_library():
    rng = np.random.default_rng(1)
    modem = Modem()
    bits = rng.integers(0, 2, 4000)
    x = channel.frequency_offset(modem.transmit(bits), 0.02, modem.sps)
    x = channel.awgn(x, noise_variance(ebn0_to_esn0_db(6.0, 2)), rng)
    expected = modem.receive(x, 4000)
    r = call("run_lab", {**QPSK, "frequency": 0.02})
    assert r["errors"] == np.count_nonzero(expected.bits != bits)
    assert r["errors"] == len(r["wrong_bits"])
    assert r["frequency"] == expected.frequency
    assert r["ber"] == r["errors"] / r["bits"]


def test_qpsk_with_every_impairment_and_little_noise_has_no_errors():
    r = call("run_lab", {**QPSK, "ebn0_db": 20.0, **EVERYTHING})
    assert r["errors"] == 0
    assert r["interval"][1] > 0


def test_a_block_of_errors_gets_no_interval():
    assert bridge.slipped(np.r_[np.zeros(2000, bool), np.arange(2000) % 2 == 0])
    assert not bridge.slipped(np.random.default_rng(1).random(4000) < 0.08)


@pytest.mark.parametrize("kind", ["sc", "coherent", "envelope"])
def test_am_is_near_theory(kind):
    r = call("run_lab", {**AM, "kind": kind})
    assert r["snr_db"] == pytest.approx(r["theory_db"], abs=0.5)


def test_fm_is_near_theory():
    r = call("run_lab", FM)
    assert r["snr_db"] == pytest.approx(r["theory_db"], abs=0.5)


@pytest.mark.parametrize("settings", [AM, FM])
def test_no_theory_is_claimed_for_a_damaged_analog_link(settings):
    assert call("run_lab", {**settings, "adc_bits": 4})["theory_db"] is None


def test_analog_impairments_run_in_hertz():
    clean, moved = (call("run_lab", {**AM, "frequency": f}) for f in (None, 3000.0))
    peaks = [r["spectrum"]["f"][int(np.argmax(r["spectrum"]["sent"]))] for r in (clean, moved)]
    got = moved["spectrum"]["f"][int(np.argmax(moved["spectrum"]["received"]))]
    assert peaks[0] == peaks[1] == 0
    assert got == pytest.approx(3000, abs=48e3 / 512)


@pytest.mark.parametrize(
    ("case", "value", "link"),
    [
        ("awgn", 0, ber.qpsk_symbol_link()),
        ("phase", 10, ber.qpsk_symbol_link(np.radians(10))),
        ("rician", 5, ber.qpsk_fading_link(5)),
        ("echo", 0.4, ber.qpsk_multipath_link([1, 0.4])),
        ("adc", 4, ber.qpsk_waveform_link(after_noise=lambda x, rng: channel.adc(x, 4))),
    ],
)
def test_ber_point_is_one_point_of_a_sweep(case, value, link):
    point = ber.sweep(link, [3.0, 5.0], 7, 50, 400_000)[1]
    s = {"case": case, "value": value, "seed": 7, "target_errors": 50, "max_bits": 400_000}
    r = call("ber_point", {**s, "ebn0_db": 5.0})
    assert (r["errors"], r["bits"], r["seed"]) == (point.errors, point.bits, 7)
    assert r["interval"] == list(point.interval)
    curve = call("ber_theory", {**s, "start": 5, "stop": 6})
    assert curve["y"][0] == pytest.approx(r["theory"])


def test_full_receiver_has_no_interval_where_it_slips():
    s = {"case": "modem", "value": 0, "seed": 1, "target_errors": 1, "max_bits": 20_000}
    assert call("ber_point", {**s, "ebn0_db": 2.0})["interval"] is None
    assert call("ber_point", {**s, "ebn0_db": 5.0})["interval"] is not None


@pytest.mark.parametrize("delay", [None, 0.3, 0.7])
def test_the_same_dot_is_the_same_symbol_in_every_stage(delay):
    # The website moves each dot from one stage to the next, so the stages must line up.
    r = call(
        "run_lab", {"mode": "qpsk", "seed": 1, "ebn0_db": 14, "frequency": 0.02, "delay": delay}
    )
    stages = [np.array(s["x"]) + 1j * np.array(s["y"]) for s in r["stages"]]
    for a, b in pairwise(stages):
        # A stage may rotate symbols slowly, so compare blocks of 10.
        n = min(len(a), len(b)) // 10 * 10
        products = (a[:n] * np.conj(b[:n])).reshape(-1, 10)
        assert np.sum(np.abs(products.sum(axis=1))) > 0.7 * np.sum(np.abs(products))
