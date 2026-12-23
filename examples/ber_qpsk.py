"""QPSK bit error rate in white noise, with and without a fixed phase error."""

from functools import partial
from pathlib import Path

import numpy as np

from sdrsim import ber, plotting, theory

SEED = 1
EBN0_DB = np.arange(0.0, 11.0)
OUT = Path(__file__).parents[1] / "docs" / "img" / "ber_qpsk.png"


def main() -> None:
    curves = []
    print("phase  Eb/N0  errors       bits  simulated     theory")
    for degrees in (0, 10, 20):
        phase = np.radians(degrees)
        expected = partial(theory.ber_qpsk_phase_error, radians=phase)
        points = ber.sweep(
            ber.qpsk_symbol_link(phase), EBN0_DB, SEED, target_errors=400, max_bits=100_000_000
        )
        curves.append(plotting.BerCurve(f"{degrees}° phase error", points, expected))
        for p in points:
            print(
                f"{degrees:4d}°  {p.ebn0_db:5.1f}  {p.errors:6d}  {p.bits:9d}"
                f"  {p.ber:9.3e}  {expected(p.ebn0_db):9.3e}"
            )
    fig = plotting.ber_figure(curves, "QPSK in white noise: simulation against theory")
    fig.savefig(OUT, dpi=160)
    print(f"seed {SEED}, saved {OUT}")


if __name__ == "__main__":
    main()
