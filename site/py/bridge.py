"""The only Python in the website: settings in, measurements and plot arrays out.

Every signal, receiver and formula comes from sdrsim. This file only picks settings, calls the
library and trims arrays for drawing. It runs unchanged in the browser and on the desktop, which is
how the two are compared.
"""

import json
from importlib.metadata import PackageNotFoundError, version

import numpy as np
from numpy.typing import ArrayLike

from sdrsim import ber, channel, theory
from sdrsim.analog import am, fm
from sdrsim.digital import qpsk
from sdrsim.digital.modem import Modem
from sdrsim.filters import lowpass_taps
from sdrsim.signal import (
    analog_noise_variance,
    ebn0_to_esn0_db,
    noise_variance,
    output_snr_db,
    power,
    to_db,
)
from sdrsim.spectrum import welch

FRAME_BITS = 4000
SHOWN_SYMBOLS = 2000
SLIP_WINDOW = 200
"""Payload bits per window when looking for a cycle slip."""
FLOOR = 1e-12
"""Added to power densities before taking dB, so that empty bands stay finite."""


def floats(values: ArrayLike) -> list[float]:
    """Plot data, rounded to 5 decimals to keep messages small. Never used for measurements."""
    return np.round(np.asarray(values, float), 5).tolist()


def iq(z: np.ndarray) -> dict:
    return {"x": floats(z.real), "y": floats(z.imag)}


def spectrum(sent: np.ndarray, received: np.ndarray, fs: float, nperseg: int) -> dict:
    f, sent_psd = welch(sent, fs, nperseg)
    _, received_psd = welch(received, fs, nperseg)
    return {
        "f": floats(f),
        "sent": floats(to_db(sent_psd * fs + FLOOR)),
        "received": floats(to_db(received_psd * fs + FLOOR)),
    }


def impaired(s: dict, x: np.ndarray, fs: float, variance: float, rng) -> np.ndarray:
    """Apply the switched-on impairments in physical order, with noise in the middle.

    Settings that are missing or None are off. Frequencies are in the units of fs.
    """
    if s.get("echo") is not None:
        x = channel.multipath(x, [1.0, s["echo"]], int(s.get("echo_delay", 4)))
    if s.get("clock_ppm") is not None:
        x = channel.clock_offset(x, s["clock_ppm"])
    if s.get("delay") is not None:
        x = channel.delay(x, s["delay"])
    if s.get("frequency") is not None:
        x = channel.frequency_offset(x, s["frequency"], fs)
    if s.get("phase_deg") is not None:
        x = channel.phase_offset(x, np.radians(s["phase_deg"]))
    if s.get("linewidth") is not None:
        x = channel.phase_noise(x, s["linewidth"], fs, rng)
    x = channel.awgn(x, variance, rng)
    if s.get("iq_gain_db") is not None:
        x = channel.iq_imbalance(x, s["iq_gain_db"], s.get("iq_phase_deg", 0.0))
    if s.get("dc") is not None:
        x = channel.dc_offset(x, s["dc"])
    if s.get("adc_bits") is not None:
        x = channel.adc(x, int(s["adc_bits"]))
    return x


def slipped(wrong: np.ndarray) -> bool:
    """Whether errors come in a block, as they do after the carrier loop slips a quarter turn.

    A slip makes half the following bits wrong. Noise alone stays below 8% at 0 dB, so 30% in any
    window means a slip.
    """
    n = len(wrong) // SLIP_WINDOW * SLIP_WINDOW
    return bool(np.any(np.mean(wrong[:n].reshape(-1, SLIP_WINDOW), axis=1) > 0.3))


def run_qpsk(s: dict) -> dict:
    """One frame through the complete modem. Frequencies are in symbol rates, delay in symbols."""
    modem = Modem()
    seed, ebn0_db = int(s["seed"]), float(s["ebn0_db"])
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, FRAME_BITS)
    sent = modem.transmit(bits)
    settings = {**s, "delay": None if s.get("delay") is None else s["delay"] * modem.sps}
    variance = float(noise_variance(ebn0_to_esn0_db(ebn0_db, qpsk.BITS_PER_SYMBOL)))
    x = impaired(settings, sent, modem.sps, variance, rng)
    r = modem.receive(x, FRAME_BITS)

    wrong = np.ones(FRAME_BITS, bool)  # bits that never came out count as errors
    wrong[: len(r.bits)] = r.bits != bits[: len(r.bits)]
    errors, slip = int(np.count_nonzero(wrong)), slipped(wrong)
    # The first payload sample on the uncorrected grid, one sample per symbol as if there were no
    # delay. It is the grid point nearest to where the timing loop took that symbol.
    taken = r.positions[min(r.payload_start, len(r.positions) - 1)]
    first = max(0, round(float(taken) / modem.sps)) * modem.sps
    show = slice(r.payload_start, r.payload_start + SHOWN_SYMBOLS)
    # The first stage, at the same scale as the later ones, which work on a leveled signal.
    raw = qpsk.matched_filter(x, modem.taps)[first :: modem.sps][:SHOWN_SYMBOLS]
    level = np.sqrt(power(r.matched[first :: modem.sps][:SHOWN_SYMBOLS]) / power(raw))
    final = r.corrected[show]
    bad = np.unique(np.flatnonzero(wrong) // 2)
    wave = slice(first, first + 60 * modem.sps)
    return {
        "mode": "qpsk",
        "seed": seed,
        "bits": FRAME_BITS,
        "errors": errors,
        "ber": errors / FRAME_BITS,
        "interval": None if slip else ber.wilson_interval(errors, FRAME_BITS),
        "slipped": slip,
        "missing": FRAME_BITS - len(r.bits),
        "theory": float(theory.ber_qpsk_awgn(ebn0_db)),
        "frequency": r.frequency,
        "stages": [
            {"name": "Matched filter", **iq(raw * level)},
            {"name": "Frequency fixed", **iq(r.matched[first :: modem.sps][:SHOWN_SYMBOLS])},
            {"name": "Timing fixed", **iq(r.timed[show])},
            {"name": "Phase fixed", **iq(final)},
        ],
        "wrong_symbols": iq(final[bad[bad < len(final)]]),
        "wrong_bits": np.flatnonzero(wrong).tolist(),
        "spectrum": spectrum(sent, x, modem.sps, 256),
        "signal": {
            "t": floats(np.arange(60 * modem.sps) / modem.sps),
            "sent": floats(sent[wave].real),
            "received": floats(x[wave].real),
        },
    }


def analog_result(s, sent, received, m, out, fs, edge, shown, wave, nperseg, expected) -> dict:
    """What the AM and FM labs share: SNR of the recovered message, and arrays to draw.

    `out` is the detector output. Its least-squares gain and offset are removed for the plots, as
    `output_snr_db` does for the measurement. `shown` samples of the message are drawn, and `wave`
    samples of the signal that carries it.
    """
    count = min(len(out), len(m))
    inner = slice(edge, count - edge)
    gain, offset = np.polyfit(m[inner], out[inner], 1)
    usable = abs(gain) > 1e-6
    recovered = (out - offset) / gain if usable else out
    show = slice(edge, edge + shown)
    points = slice(edge, count - edge, max(1, (count - 2 * edge) // SHOWN_SYMBOLS))
    return {
        "mode": s["mode"],
        "seed": int(s["seed"]),
        "seconds": (count - 2 * edge) / fs,
        "snr_db": output_snr_db(out[inner], m[inner]),
        "theory_db": expected,
        "iq": iq(received[points]),
        "iq_sent": iq(sent[points]),
        "spectrum": spectrum(sent, received, fs, nperseg),
        "signal": {
            "t": floats(np.arange(wave) / fs * 1e3),
            "sent": floats(sent[edge : edge + wave].real),
            "received": floats(received[edge : edge + wave].real),
        },
        "message": {
            "t": floats(np.arange(shown) / fs * 1e3),
            "sent": floats(m[show]),
            "recovered": floats(recovered[show]),
            "error": floats(recovered[show] - m[show]),
        },
    }


def undamaged(s: dict) -> bool:
    """True if nothing but noise is switched on, which is the case the formulas describe."""
    keys = ("echo", "clock_ppm", "frequency", "phase_deg", "linewidth", "iq_gain_db", "dc")
    return all(s.get(k) is None for k in (*keys, "adc_bits"))


def run_am(s: dict) -> dict:
    """A tone sent as AM. gamma_db is the input SNR in the 5 kHz message bandwidth."""
    fs, w = 48e3, 5e3
    taps = lowpass_taps(w, fs, 301)
    m = np.cos(2 * np.pi * float(s["tone"]) / fs * np.arange(96_000))
    kind, mu, gamma_db = s["kind"], float(s["mu"]), float(s["gamma_db"])
    sent = am.modulate_sc(m) if kind == "sc" else am.modulate_lc(m, mu)
    rng = np.random.default_rng(int(s["seed"]))
    x = impaired(s, sent, fs, analog_noise_variance(gamma_db, power(sent), fs, w), rng)
    out = (am.envelope if kind == "envelope" else am.coherent)(x, taps)
    expected = None
    if undamaged(s) and kind == "sc":
        expected = float(theory.snr_dsb_sc(gamma_db))
    elif undamaged(s) and (kind == "coherent" or mu <= 1 and gamma_db >= 15):
        expected = float(theory.snr_dsb_lc(gamma_db, mu, 0.5))
    return analog_result(s, sent, x, m, out, fs, 601, 240, 240, 512, expected)


def run_fm(s: dict) -> dict:
    """A tone sent as FM. cnr_db is the SNR in the Carson bandwidth, for W = 15 kHz."""
    fs, w = 960e3, 15e3
    beta, cnr_db = float(s["beta"]), float(s["cnr_db"])
    deviation = beta * w
    half_band = fm.carson_bandwidth(deviation, w) / 2
    m = np.cos(2 * np.pi * float(s["tone"]) / fs * np.arange(200_000))
    sent = fm.modulate(m, deviation, fs)
    rng = np.random.default_rng(int(s["seed"]))
    x = impaired(s, sent, fs, analog_noise_variance(cnr_db, 1.0, fs, 2 * half_band), rng)
    out = fm.demodulate(
        x, deviation, fs, lowpass_taps(half_band, fs, 513), lowpass_taps(w, fs, 2001)
    )
    expected = float(theory.snr_fm_clicks(cnr_db, beta)) if undamaged(s) else None
    return analog_result(s, sent, x, m, out, fs, 2400, 2560, 320, 1024, expected)


def run_lab(s: dict) -> dict:
    return {"qpsk": run_qpsk, "am": run_am, "fm": run_fm}[s["mode"]](s)


CASES = {
    "awgn": (lambda v: ber.qpsk_symbol_link(), lambda db, v: theory.ber_qpsk_awgn(db)),
    "phase": (
        lambda v: ber.qpsk_symbol_link(np.radians(v)),
        lambda db, v: theory.ber_qpsk_phase_error(db, np.radians(v)),
    ),
    "rician": (ber.qpsk_fading_link, theory.ber_qpsk_rician),
    "echo": (
        lambda v: ber.qpsk_multipath_link([1.0, v]),
        lambda db, v: theory.ber_qpsk_multipath(db, [1.0, v]),
    ),
    "adc": (
        lambda v: ber.qpsk_waveform_link(after_noise=lambda x, rng: channel.adc(x, int(v))),
        lambda db, v: theory.ber_qpsk_adc(db, int(v), 4),
    ),
    "modem": (lambda v: ber.qpsk_modem_link(), lambda db, v: theory.ber_qpsk_awgn(db)),
}
"""For each case, its link and its reference curve as functions of one setting."""

MODEM_SLIPS_BELOW_DB = 3.0
"""Below about 2 dB the carrier loop slips (docs/PLAN.md, Phase 4); one more dB for safety."""


def ber_point(s: dict) -> dict:
    """Measure one Eb/N0. Each point has its own random stream, so points can run in any order."""
    link, reference = CASES[s["case"]]
    db = float(s["ebn0_db"])
    block = 20_000 if s["case"] == "modem" else 200_000
    (p,) = ber.sweep(
        link(s["value"]), [db], int(s["seed"]), int(s["target_errors"]), int(s["max_bits"]), block
    )
    bursts = s["case"] == "modem" and db < MODEM_SLIPS_BELOW_DB
    return {
        "ebn0_db": db,
        "errors": p.errors,
        "bits": p.bits,
        "ber": p.ber,
        "interval": None if bursts else p.interval,
        "theory": float(reference(np.array([db]), s["value"])[0]),
        "seed": int(s["seed"]),
    }


def ber_theory(s: dict) -> dict:
    db = np.linspace(float(s["start"]), float(s["stop"]), 121)
    return {"x": floats(db), "y": CASES[s["case"]][1](db, s["value"]).tolist()}


def info(_: dict) -> dict:
    try:
        installed = version("sdrsim")
    except PackageNotFoundError:
        installed = "unknown"
    return {"sdrsim": installed, "numpy": np.__version__}


FUNCTIONS = {f.__name__: f for f in (run_lab, ber_point, ber_theory, info)}


def call(name: str, settings_json: str) -> str:
    """The single entry point: a function name and JSON settings in, JSON results out."""
    return json.dumps(FUNCTIONS[name](json.loads(settings_json)), allow_nan=False)
