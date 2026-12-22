"""The complete QPSK receiver: what each stage does, and what synchronization costs in BER."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sdrsim import ber, channel, plotting, theory
from sdrsim.digital import qpsk
from sdrsim.digital.modem import Modem
from sdrsim.signal import ebn0_to_esn0_db, noise_variance

SEED = 1
EBN0_DB = np.arange(0.0, 9.0)
FRAME_BITS = 20_000
OUT = Path(__file__).parents[1] / "docs" / "img"


def stages() -> None:
    """One frame at 12 dB with a 3% frequency offset, half a symbol of delay and 40 degrees."""
    modem = Modem()
    rng = np.random.default_rng(SEED)
    bits = rng.integers(0, 2, 6000)
    x = channel.delay(modem.transmit(bits), modem.sps / 2)
    x = channel.phase_offset(channel.frequency_offset(x, 0.03, modem.sps), np.radians(40))
    x = channel.awgn(x, noise_variance(ebn0_to_esn0_db(12.0, qpsk.BITS_PER_SYMBOL)), rng)
    r = modem.receive(x, len(bits))
    print(f"demo frame: {np.count_nonzero(r.bits != bits)} errors, offset {r.frequency:.5f}")

    show = slice(r.payload_start, r.payload_start + 1500)
    start = (len(modem.taps) - 1) // 2 + modem.sps * r.payload_start
    unsynchronized = qpsk.matched_filter(x, modem.taps)[start :: modem.sps][:1500]
    panels = [
        ("Matched filter only", unsynchronized),
        ("+ frequency", r.matched[start :: modem.sps][:1500]),
        ("+ timing", r.timed[show]),
        ("+ carrier and frame", r.corrected[show]),
    ]
    fig = plotting.constellation_figure(panels, "QPSK receiver, stage by stage (Eb/N0 = 12 dB)")
    fig.savefig(OUT / "qpsk_stages.png", dpi=160)

    count = 1500
    symbol = np.arange(count)
    timing = (r.positions[:count] - r.positions[0]) / modem.sps - symbol
    loops = [
        ("Timing loop: moves the sampling instant", "Symbols", timing),
        ("Carrier loop: phase removed", "Degrees", np.degrees(r.phases[:count])),
    ]
    fig = plotting.traces_figure(symbol, loops, "Symbol", "The loops locking on")
    fig.savefig(OUT / "qpsk_loops.png", dpi=160)

    # A finer waveform for the eye, without noise.
    fine = Modem(sps=32)
    wave = qpsk.matched_filter(fine.transmit(bits[:1000]), fine.taps).real
    first = (len(fine.taps) - 1) // 2 + 100 * fine.sps
    fig = plotting.eye_figure(wave, fine.sps, first, 300, "Eye diagram after the matched filter")
    fig.savefig(OUT / "qpsk_eye.png", dpi=160)


def measure(case: tuple[str, float]) -> ber.BerPoint:
    kind, ebn0_db = case
    link = ber.qpsk_waveform_link() if kind == "ideal" else ber.qpsk_modem_link()
    # At least about 100 frames, so that rare events such as cycle slips are seen, and 1000 errors.
    target = max(1000, int(100 * FRAME_BITS * theory.ber_qpsk_awgn(ebn0_db)))
    (point,) = ber.sweep(link, [ebn0_db], SEED, target, 20_000_000, FRAME_BITS)
    return point


def synchronization_loss() -> None:
    # Longest first, so that the workers finish together.
    cases = [(kind, db) for db in EBN0_DB[::-1] for kind in ("real", "ideal")]
    with ProcessPoolExecutor(4) as pool:
        found = dict(zip(cases, pool.map(measure, cases), strict=True))
    ideal = [found["ideal", db] for db in EBN0_DB]
    real = [found["real", db] for db in EBN0_DB]
    print("Eb/N0  theory     ideal sync  full receiver  errors      bits  loss (95% interval)")
    for i, r in zip(ideal, real, strict=True):
        loss, high, low = (r.ebn0_db - theory.ebn0_db_qpsk(p) for p in (r.ber, *r.interval[::-1]))
        print(
            f"{r.ebn0_db:5.1f}  {theory.ber_qpsk_awgn(r.ebn0_db):.3e}  {i.ber:.3e}   {r.ber:.3e}"
            f"      {r.errors:6d}  {r.bits:8d}  {loss:.2f} dB ({low:.2f} to {high:.2f})"
        )
    curves = [
        plotting.BerCurve("Ideal synchronization", ideal, theory.ber_qpsk_awgn),
        plotting.BerCurve("Full receiver", real),
    ]
    fig = plotting.ber_figure(curves, "QPSK with RRC pulses: the cost of synchronization")
    fig.savefig(OUT / "qpsk_sync_loss.png", dpi=160)


if __name__ == "__main__":
    stages()
    synchronization_loss()
    print(f"seed {SEED}, saved to {OUT}")
