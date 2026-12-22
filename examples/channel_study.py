"""How each channel impairment changes the QPSK bit error rate."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from sdrsim import ber, plotting, theory
from sdrsim.channel import (
    Channel,
    adc,
    clock_offset,
    dc_offset,
    iq_imbalance,
    phase_noise,
)

SEED = 1
OUT = Path(__file__).parents[1] / "docs" / "img"
FADING = (("Rayleigh", 0.0), ("Rician, K = 10 dB", 10.0), ("No fading", None))
MULTIPATH = (("Echo of 0.4", (1.0, 0.4)), ("Echoes of 0.6 and 0.5", (1.0, 0.6, 0.5)))
LINEWIDTHS = (0.0, 1e-5, 1e-4)
BANDWIDTHS = tuple(np.round(np.geomspace(0.003, 0.1, 8), 4))
LOOP_EBN0 = 7.0
ADC_BITS = tuple(range(1, 9))
ADC_EBN0 = 8.0
RECEIVER_EBN0 = 7.0

# Front-end and oscillator faults for the full receiver, at 4 samples per symbol.
BEFORE = {
    "clock 50 ppm": lambda x, rng: clock_offset(x, 50),
    "phase noise 1e-5": lambda x, rng: phase_noise(x, 1e-5, 4, rng),
}
AFTER = {
    "IQ 0.5 dB, 3 deg": lambda x, rng: iq_imbalance(x, 0.5, 3.0),
    "DC 0.02": lambda x, rng: dc_offset(x, 0.02),
    "ADC 6 bits": lambda x, rng: adc(x, 6),
    "ADC 4 bits": lambda x, rng: adc(x, 4),
}
ALL = tuple(name for name in (*BEFORE, *AFTER) if name != "ADC 4 bits")


def measure(case: tuple) -> ber.BerPoint:
    kind, setting, ebn0_db = case
    stop = dict(target_errors=1000, max_bits=20_000_000)
    if kind == "fading":
        link = ber.qpsk_symbol_link() if setting is None else ber.qpsk_fading_link(setting)
    elif kind == "multipath":
        link = ber.qpsk_multipath_link(setting)
    elif kind == "loop":
        link = ber.qpsk_carrier_loop_link(*setting)
        stop = dict(target_errors=10**9, max_bits=2_000_000, block_bits=20_000)
    elif kind == "adc":
        stage = None if setting is None else lambda x, rng: adc(x, setting)
        link = ber.qpsk_waveform_link(after_noise=stage)
    else:
        link = ber.qpsk_modem_link(
            before_noise=Channel([f for name, f in BEFORE.items() if name in setting]),
            after_noise=Channel([f for name, f in AFTER.items() if name in setting]),
        )
        stop = dict(target_errors=10**9, max_bits=4_000_000, block_bits=20_000)
    return ber.sweep(link, [ebn0_db], SEED, **stop)[0]


def report(name: str, point: ber.BerPoint, expected: float) -> None:
    print(
        f"  {name:32s} {point.ebn0_db:5.1f} dB  {point.errors:7d} / {point.bits:9d}"
        f"  {point.ber:.3e}  theory {expected:.3e}"
    )


def main() -> None:
    db_fading, db_multipath = np.arange(0.0, 31.0, 3), np.arange(0.0, 13.0, 1.5)
    cases = [("receiver", s, RECEIVER_EBN0) for s in ((), *((n,) for n in (*BEFORE, *AFTER)), ALL)]
    cases += [("loop", (b, w), LOOP_EBN0) for w in LINEWIDTHS for b in BANDWIDTHS]
    cases += [("adc", b, ADC_EBN0) for b in (None, *ADC_BITS)]
    fading_grid = {name: db_fading if k is not None else np.arange(0.0, 10.0) for name, k in FADING}
    cases += [("fading", k, db) for name, k in FADING for db in fading_grid[name]]
    cases += [("multipath", taps, db) for _, taps in MULTIPATH for db in db_multipath]
    with ProcessPoolExecutor(4) as pool:
        found = dict(zip(cases, pool.map(measure, cases), strict=True))

    print("Fading")
    curves = []
    for name, k in FADING:
        f = theory.ber_qpsk_awgn if k is None else partial(theory.ber_qpsk_rician, k=k)
        points = [found["fading", k, db] for db in fading_grid[name]]
        for p in points:
            report(name, p, float(f(p.ebn0_db)))
        curves.append(plotting.BerCurve(name, points, f))
    fig = plotting.ber_figure(curves, "QPSK in fading, with a known channel")
    fig.savefig(OUT / "fading.png", dpi=160)

    print("Multipath, no equalizer")
    curves = []
    for name, taps in MULTIPATH:
        f = partial(theory.ber_qpsk_multipath, taps=taps)
        points = [found["multipath", taps, db] for db in db_multipath]
        for p in points:
            report(name, p, float(f(p.ebn0_db)))
        curves.append(plotting.BerCurve(name, points, f))
    fig = plotting.ber_figure(curves, "Multipath without an equalizer")
    fig.savefig(OUT / "multipath.png", dpi=160)

    print("Carrier loop with phase noise")
    curves = []
    fine = np.geomspace(BANDWIDTHS[0], BANDWIDTHS[-1], 80)

    def loop_theory(b: float, w: float) -> float:
        return theory.ber_qpsk_phase_jitter(LOOP_EBN0, theory.carrier_jitter(LOOP_EBN0, b, w))

    for w in LINEWIDTHS:
        points = [found["loop", (b, w), LOOP_EBN0] for b in BANDWIDTHS]
        for b, p in zip(BANDWIDTHS, points, strict=True):
            report(f"linewidth {w:g}, BnT {b:g}", p, loop_theory(b, w))
        curve = np.array([loop_theory(b, w) for b in fine])
        curves.append(
            plotting.ParameterCurve(
                f"Linewidth {w:.0e}" if w else "No phase noise", BANDWIDTHS, points, fine, curve
            )
        )
    fig = plotting.ber_parameter_figure(
        curves,
        f"Carrier loop at {LOOP_EBN0:g} dB: lines are linear theory, outliers are cycle slips",
        "Loop bandwidth Bn T (linewidths in cycles per symbol)",
        log_x=True,
    )
    fig.savefig(OUT / "phase_noise.png", dpi=160)

    print("ADC, ideal synchronization")
    points = [found["adc", b, ADC_EBN0] for b in ADC_BITS]
    model = np.array([float(theory.ber_qpsk_adc(ADC_EBN0, b, sps=4)) for b in ADC_BITS])
    report("no ADC", found["adc", None, ADC_EBN0], float(theory.ber_qpsk_awgn(ADC_EBN0)))
    for b, p, m in zip(ADC_BITS, points, model, strict=True):
        report(f"{b} bits, loss {ADC_EBN0 - theory.ebn0_db_qpsk(p.ber):.2f} dB", p, m)
    fig = plotting.ber_parameter_figure(
        [
            plotting.ParameterCurve(
                "Rounding-noise model", ADC_BITS, points, np.array(ADC_BITS), model
            )
        ],
        f"QPSK needs few ADC bits (Eb/N0 = {ADC_EBN0:g} dB, 4 samples per symbol)",
        "ADC bits",
        reference=("No ADC", float(theory.ber_qpsk_awgn(ADC_EBN0))),
    )
    fig.savefig(OUT / "adc_bits.png", dpi=160)

    print(f"Full receiver at {RECEIVER_EBN0:g} dB: loss from theory (95% interval)")
    for setting in [c[1] for c in cases if c[0] == "receiver"]:
        p = found["receiver", setting, RECEIVER_EBN0]
        loss, high, low = (
            RECEIVER_EBN0 - theory.ebn0_db_qpsk(b) for b in (p.ber, *p.interval[::-1])
        )
        name = "everything, 6 bits" if setting == ALL else (setting or ("no impairment",))[0]
        print(f"  {name:20s} {p.errors:6d} errors  {loss:.2f} dB ({low:.2f} to {high:.2f})")
    print(f"seed {SEED}, saved to {OUT}")


if __name__ == "__main__":
    main()
