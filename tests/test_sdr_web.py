"""Cross-check with sdr-web, an independent JavaScript implementation of the same radio.

tests/data/sdr_web.json holds results of its unmodified code; tools/sdr_web_reference.mjs makes it.
To see the comparison as a table:

    uv run pytest -s -m "slow or not slow" tests/test_sdr_web.py
"""

import base64
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2

from sdrsim import ber, channel, theory
from sdrsim.analog import am, fm
from sdrsim.digital.modem import Modem
from sdrsim.filters import lowpass_taps, rrc_taps
from sdrsim.signal import analog_noise_variance, output_snr_db, power, to_db

WEB = json.loads((Path(__file__).parent / "data" / "sdr_web.json").read_text())
BITS = 2_000_000

# The Python twin of each link in the script. sdr-web scales its multipath taps to unit energy.
TWINS = {
    "awgn": ber.qpsk_waveform_link(),
    "phase_error": ber.qpsk_symbol_link(np.radians(20)),
    "rayleigh": ber.qpsk_fading_link(0.0),
    "rician": ber.qpsk_fading_link(10.0),
    "multipath": ber.qpsk_multipath_link(np.array([1, 0.4]) / np.sqrt(1.16)),
    "adc_2_bits": ber.qpsk_waveform_link(after_noise=lambda x, rng: channel.adc(x, 2)),
    "adc_4_bits": ber.qpsk_waveform_link(after_noise=lambda x, rng: channel.adc(x, 4)),
}
RECEIVER_TWINS = {
    "receiver": ber.qpsk_modem_link(),
    "receiver_phase_noise": ber.qpsk_modem_link(
        before_noise=lambda x, rng: channel.phase_noise(x, 5e-5, 4, rng)
    ),
}


def compare(twins, block_bits):
    """Pooled chi-squared test, at the 0.1% level, that both programs have the same error rates."""
    z = []
    print()
    for name, link in twins.items():
        web = WEB["ber"][name]
        (ours,) = ber.sweep(
            link, [web["ebn0_db"]], 1, target_errors=10**9, max_bits=BITS, block_bits=block_bits
        )
        p = (ours.errors + web["errors"]) / (ours.bits + web["bits"])
        spread = np.sqrt(p * (1 - p) * (1 / ours.bits + 1 / web["bits"]))
        web_ber = web["errors"] / web["bits"]
        z.append((ours.ber - web_ber) / spread)
        print(
            f"{name:22s} {web['ebn0_db']:3d} dB  python {ours.ber:.3e} ({ours.errors})"
            f"  sdr-web {web_ber:.3e} ({web['errors']})  z = {z[-1]:+.2f}"
        )
    assert np.sum(np.square(z)) < chi2.ppf(0.999, len(z)), f"z-scores {np.round(z, 2)}"


def test_error_rates_agree():
    compare(TWINS, block_bits=200_000)


@pytest.mark.slow
def test_full_receivers_agree():
    compare(RECEIVER_TWINS, block_bits=20_000)


@pytest.mark.parametrize("case", WEB["rrc"], ids=lambda c: f"beta {c['beta']}")
def test_rrc_taps_are_identical(case):
    ours = rrc_taps(case["beta"], case["sps"], case["span"])
    np.testing.assert_allclose(ours, case["taps"], atol=1e-12)


def test_theory_curves_are_identical():
    web = WEB["theory"]
    db = np.array(web["ebn0_db"])
    for name, ours in {
        "awgn": theory.ber_qpsk_awgn(db),
        "phase_error_20_deg": theory.ber_qpsk_phase_error(db, np.radians(20)),
        "rayleigh": theory.ber_qpsk_rayleigh(db),
        "rician_10_db": theory.ber_qpsk_rician(db, 10.0),
    }.items():
        np.testing.assert_allclose(ours, web[name], rtol=1e-6, err_msg=name)


def test_our_receiver_decodes_a_transmission_from_sdr_web():
    """12 dB, frequency offset 2% of the symbol rate, 0.3 symbols of delay and 70 degrees."""
    frame = WEB["frame"]
    samples = np.frombuffer(base64.b64decode(frame["iq_float32_base64"]), "<f4").astype(float)
    modem = Modem()
    # The frame formats differ only in their known symbols.
    preamble = np.array(frame["preamble_re"]) + 1j * np.array(frame["preamble_im"])
    object.__setattr__(modem, "preamble", preamble)
    bits = np.array([int(b) for b in frame["bits"]])
    received = modem.receive(samples[::2] + 1j * samples[1::2], len(bits))
    assert received.frequency == pytest.approx(frame["frequency"], abs=1e-3)
    np.testing.assert_array_equal(received.bits, bits)


def test_analog_output_snr_agrees():
    """Same tones, bandwidths and noise. The filters differ, which allows a few tenths of a dB."""
    n, rng = 1_000_000, np.random.default_rng(1)
    inner = slice(3000, -3000)
    ours = {}

    fs, w = 48e3, 5e3
    m = np.sin(2 * np.pi * 1000 / fs * np.arange(n))
    x = am.modulate_lc(m, 0.8)
    # sdr-web states gamma relative to the unmodulated carrier. Here it is relative to all power.
    gamma_db = WEB["analog"]["am_coherent"]["gamma_db"] + to_db(power(x))
    y = channel.awgn(x, analog_noise_variance(gamma_db, power(x), fs, w), rng)
    taps = lowpass_taps(w, fs, 501)
    ours["am_coherent"] = output_snr_db(am.coherent(y, taps)[inner], m[inner])
    ours["am_envelope"] = output_snr_db(am.envelope(y, taps)[inner], m[inner])

    fs, w, deviation = 384e3, 3e3, 15e3
    m = np.sin(2 * np.pi * 1000 / fs * np.arange(n))
    x = fm.modulate(m, deviation, fs)
    y = channel.awgn(
        x, analog_noise_variance(WEB["analog"]["fm_beta_5"]["gamma_db"], 1.0, fs, w), rng
    )
    if_taps = lowpass_taps(fm.carson_bandwidth(deviation, w) / 2, fs, 513)
    z = fm.demodulate(y, deviation, fs, if_taps, lowpass_taps(w, fs, 4001))
    ours["fm_beta_5"] = output_snr_db(z[inner], m[inner])

    print()
    for name, snr in ours.items():
        web = to_db(1 / np.mean(1 / 10 ** (np.array(WEB["analog"][name]["snr_db"]) / 10)))
        print(f"{name:12s} python {snr:.2f} dB  sdr-web {web:.2f} dB")
        assert snr == pytest.approx(web, abs=0.4), name
