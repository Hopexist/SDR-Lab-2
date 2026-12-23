"""AM: output SNR of three receivers in noise, and what over-modulation does to an envelope."""

from functools import partial
from pathlib import Path

import numpy as np

from sdrsim import channel, plotting, theory
from sdrsim.analog import am
from sdrsim.filters import lowpass_taps
from sdrsim.signal import analog_noise_variance, output_snr_db, power

SEED = 1
FS = 48e3
W = 5e3
TONE = 1500.0
MU = 0.8
TAPS = lowpass_taps(W, FS, 301)
INNER = slice(len(TAPS), -len(TAPS))
GAMMA_DB = np.arange(-10.0, 31.0, 2.5)
OUT = Path(__file__).parents[1] / "docs" / "img"


def tone(n: int) -> np.ndarray:
    return np.cos(2 * np.pi * TONE / FS * np.arange(n))


def snr_study() -> None:
    m = tone(1_000_000)
    lc = am.modulate_lc(m, MU)
    lc_theory = partial(theory.snr_dsb_lc, mu=MU, message_power=0.5)
    cases = [
        ("DSB-SC, coherent", am.modulate_sc(m), am.coherent, theory.snr_dsb_sc),
        (f"DSB-LC (μ = {MU}), coherent", lc, am.coherent, lc_theory),
        (f"DSB-LC (μ = {MU}), envelope (simulation only)", lc, am.envelope, None),
    ]
    curves = []
    for label, x, detect, expected in cases:
        rng = np.random.default_rng(SEED)
        out = []
        for gamma_db in GAMMA_DB:
            variance = analog_noise_variance(gamma_db, power(x), FS, W)
            y = detect(channel.awgn(x, variance, rng), TAPS)
            out.append(output_snr_db(y[INNER], m[INNER]))
        curves.append(plotting.SnrCurve(label, GAMMA_DB, np.array(out), expected))
    print("gamma  SC coh  theory  LC coh  theory  LC env   (dB)")
    for i, g in enumerate(GAMMA_DB):
        sc, coh, env = (c.output_db[i] for c in curves)
        print(
            f"{g:5.1f}  {sc:6.2f}  {theory.snr_dsb_sc(g):6.2f}"
            f"  {coh:6.2f}  {lc_theory(g):6.2f}  {env:6.2f}"
        )
    fig = plotting.snr_figure(
        curves,
        "AM in white noise: lines are theory, markers simulation",
        "Input SNR in the message bandwidth, γ (dB)",
    )
    fig.savefig(OUT / "am_snr.png", dpi=160)


def overmodulation() -> None:
    m = tone(4800)
    show = slice(2000, 2000 + 128)  # four periods
    panels = []
    for mu in (0.8, 1.5):
        x = am.modulate_lc(m, mu)
        for name, detect in (("envelope", am.envelope), ("coherent", am.coherent)):
            y = detect(x, TAPS)
            print(f"mu = {mu}, {name}, no noise: {output_snr_db(y[INNER], m[INNER]):5.1f} dB")
            if (mu, name) == (0.8, "coherent"):
                continue  # looks the same as the envelope at this index
            recovered = np.zeros_like(y)
            recovered[INNER] = am.remove_carrier(y[INNER], mu)
            panels.append((f"μ = {mu}, {name} detector", recovered[show]))
    t_ms = np.arange(128) / FS * 1e3
    fig = plotting.recovery_figure(t_ms, m[show], panels, "Over-modulation breaks the envelope")
    fig.savefig(OUT / "am_overmodulation.png", dpi=160)


if __name__ == "__main__":
    snr_study()
    overmodulation()
    print(f"seed {SEED}, saved to {OUT}")
