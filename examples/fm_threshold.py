"""FM: output SNR through the threshold, and what clicks look like."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from sdrsim import channel, plotting, theory
from sdrsim.analog import fm
from sdrsim.filters import lowpass_taps
from sdrsim.signal import analog_noise_variance, output_snr_db, to_db

SEED = 1
FS = 960e3
W = 15e3
TONE = 1500.0
AUDIO = lowpass_taps(W, FS, 2001)
INNER = slice(2400, -2400)
BETAS = (2, 5, 10)
CNR_DB = np.arange(2.0, 21.0, 1.5)
OUT = Path(__file__).parents[1] / "docs" / "img"


def tone(n: int) -> np.ndarray:
    return np.cos(2 * np.pi * TONE / FS * np.arange(n))


def receive(m: np.ndarray, beta: float, cnr_db: float) -> np.ndarray:
    """Send m at the given CNR in the Carson bandwidth and demodulate it."""
    deviation = beta * W
    half_band = fm.carson_bandwidth(deviation, W) / 2
    variance = analog_noise_variance(cnr_db, 1.0, FS, 2 * half_band)
    rng = np.random.default_rng([SEED, beta, round(cnr_db * 10)])
    x = channel.awgn(fm.modulate(m, deviation, FS), variance, rng)
    return fm.demodulate(x, deviation, FS, lowpass_taps(half_band, FS, 513), AUDIO)


def measure(case: tuple[int, float]) -> float:
    m = tone(1_000_000)
    return output_snr_db(receive(m, *case)[INNER], m[INNER])


def threshold_study() -> None:
    cases = [(beta, cnr) for beta in BETAS for cnr in CNR_DB]
    with ProcessPoolExecutor(4) as pool:
        measured = np.reshape(list(pool.map(measure, cases)), (len(BETAS), -1))
    curves = []
    for beta, out in zip(BETAS, measured, strict=True):
        model = partial(theory.snr_fm_clicks, beta=beta)
        simple = theory.snr_fm(CNR_DB + to_db(2 * (beta + 1)), beta, 0.5)
        print(f"beta = {beta}\n  CNR  simulated  click model  simple formula   (dB)")
        for row in zip(CNR_DB, out, model(CNR_DB), simple, strict=True):
            print("{:5.1f}  {:9.2f}  {:11.2f}  {:14.2f}".format(*row))
        # Threshold: where the output falls 1 dB below the simple formula.
        print(f"  threshold: {np.interp(1.0, (out - simple + 2), CNR_DB):.1f} dB CNR")
        curves.append(plotting.SnrCurve(f"β = {beta}", CNR_DB, out, model))
    fig = plotting.snr_figure(
        curves,
        "The FM threshold: lines are the click model, markers simulation",
        "Carrier-to-noise ratio in the Carson bandwidth (dB)",
    )
    fig.savefig(OUT / "fm_threshold.png", dpi=160)


def clicks() -> None:
    m = tone(12_000)
    show = slice(4000, 4000 + 2560)  # four periods
    panels = [(f"CNR {cnr:.0f} dB", receive(m, 5, cnr)[show]) for cnr in (12.0, 8.0, 5.0)]
    t_ms = np.arange(2560) / FS * 1e3
    fig = plotting.recovery_figure(t_ms, m[show], panels, "Clicks below the FM threshold (β = 5)")
    fig.savefig(OUT / "fm_clicks.png", dpi=160)


if __name__ == "__main__":
    threshold_study()
    clicks()
    print(f"seed {SEED}, saved to {OUT}")
