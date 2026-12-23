# Plan

Conventions, layout and working rules are in [CLAUDE.md](../CLAUDE.md). Each phase ends with green tests, a commit and a
short report.

- [x] Phase 0: foundations
- [x] Phase 1: channel core, and the first BER curve
- [x] Phase 2: AM
- [x] Phase 3: FM
- [x] Phase 4: QPSK waveform and synchronization
- [x] Phase 5: remaining impairments and the BER study
- [x] Phase 6: README, CI and cross-check with sdr-web
- [x] Phase 7: website that runs this package in the browser
- [x] Phase 8: website redesign
- [x] Phase 9: a home page for newcomers, and a warmer theme

The first BER curve comes early, on purpose. It proves the noise scaling, which everything after it depends on.

## Phase 0: foundations

Build: `uv` project, ruff, pytest with a `slow` marker; `signal.py`, `filters.py`, `spectrum.py`.

Done when:
- RRC taps have unit energy, including at the two singular points `t = 0` and `t = ±T/(4β)`.
- RRC convolved with itself, sampled at the symbol rate, has residual ISI below -40 dB (β = 0.35, span 10).
- Lowpass and Welch agree with scipy.
- dB conversions are checked against hand-computed values.

Result: all met, 50 tests. RRC pair ISI is -42.9 dB. The RRC taps are also checked against a numerical integral of the
square-root raised-cosine spectrum, for roll-offs that put samples exactly on the singular points.

## Phase 1: channel core, and the first BER curve

Build: AWGN, phase offset and frequency offset; Gray QPSK map/demap at one sample per symbol; `theory.py`; `ber.py`.

| Case | Theory |
|---|---|
| QPSK, AWGN | `Pb = Q(sqrt(2 Eb/N0))` |
| QPSK, fixed phase error φ | `Pb = ½[Q(A(cos φ − sin φ)) + Q(A(cos φ + sin φ))]`, `A = sqrt(2 Eb/N0)` |

The harness runs blocks until a target error count (default 100) or a bit limit, returns errors, bits and a 95% Wilson
interval, and gives each point its own child seed so adding a point doesn't change the others.

Done when:
- Measured SNR is within 0.1 dB of the requested value.
- The AWGN and phase-error curves agree with theory from 0 to 10 dB.
- The first figure exists: simulated and theoretical QPSK BER.

Result: all met. One pooled chi-squared test per curve, 10 million bits per point, 0 to 10 dB, passes at 0°, 10° and 20°
of phase error. Another test confirms that this check would catch a 0.25 dB noise error.

![QPSK bit error rate](img/ber_qpsk.png)

In the figure (seed 1), the 20° point at 9 dB is 3.6 standard deviations above theory: 965 errors, 860 expected. It is
chance, not a bug: 1500 other seeds at that point gave 1,292,435 errors for 1,290,740 expected, with the spread between
seeds that theory predicts. The seed was kept.

At 7 dB with no phase error, the same script counts 464 errors in 600,000 bits (seed 1): 7.73e-4 measured (95%
interval 7.06e-4 to 8.47e-4), 7.73e-4 in theory.

`Channel([...])`, which chains impairments, was left to Phase 5.

## Phase 2: AM

Build: DSB-SC `s = m` and DSB-LC `s = 1 + μm` with `|m| ≤ 1`; coherent and envelope detectors.

| Case | Output SNR |
|---|---|
| DSB-SC, coherent | `γ` |
| DSB-LC, coherent (and envelope at high SNR) | `γ μ²Pm / (1 + μ²Pm)` |
| Coherent with phase error φ | signal scaled by `cos φ` |

`γ = P/(Nc W)` and `Pm` is the message power (½ for a tone).

Done when:
- With no noise the message is recovered, away from the filter edges.
- Output SNR is within 0.5 dB of theory at γ = 30 dB.
- Figures show the envelope detector falling away from the coherent one at low SNR, and distortion for μ > 1.

Result: all met (seed 1, μ = 0.8, tone message, 1 million samples per point).

| γ | DSB-SC (theory) | DSB-LC coherent (theory) | DSB-LC envelope |
|---|---|---|---|
| 30 dB | 30.06 (30.00) | 23.90 (23.85) | 23.95 |
| 10 dB | 10.06 (10.00) | 3.91 (3.85) | 3.74 |
| 0 dB | 0.05 (0.00) | -6.10 (-6.15) | -9.33 |
| -10 dB | -9.96 (-10.00) | -16.12 (-16.15) | -26.68 |

![AM output SNR](img/am_snr.png)
![Over-modulation](img/am_overmodulation.png)

Two small effects, both checked:
- Everything reads about 0.05 dB high. The real lowpass has a noise bandwidth of 4935 Hz, not the ideal 5000 Hz, which
  is worth 0.053 dB.
- At moderate SNR the envelope detector beats the coherent one by about 0.1 dB. Part is its second filter. The rest is
  real: 1 + μm is never negative and neither is a magnitude, so impossible values are rejected near the troughs. It
  vanishes at μ = 0.3, and clipping the coherent output at zero gains too.

The detected envelope has no simple closed form after its second filter. Before that filter it is Rice distributed, and
the tests check it against the exact moments, including below threshold.

## Phase 3: FM

Build: phase-accumulator modulator; receive (IF) filter of Carson bandwidth `2(Δf + W)`; discriminator
`angle(x[n] conj(x[n−1]))`; optional 75 µs pre-emphasis and de-emphasis.

Theory above threshold: `SNR_out = 3 β² Pm γ`, with `β = Δf/W`.

The IF filter is not optional: without it, noise outside the signal band raises the threshold.

Done when:
- 99% of the signal power is inside the Carson bandwidth for the tested settings.
- Output SNR is within 0.5 dB of theory well above threshold.
- A figure of output SNR against CNR, for several β, shows the threshold near 10 dB CNR.

Result: all met (seed 1, tone message, W = 15 kHz, 1 million samples per point). Better than planned: Rice's click model
gives a theory curve through the threshold, where the simple formula fails.

| β | CNR | Simulated | Click model | Simple formula |
|---|---|---|---|---|
| 5 | 20 dB | 46.7 dB | 46.5 dB | 46.5 dB |
| 5 | 8 dB | 29.1 dB | 28.9 dB | 34.5 dB |
| 5 | 5 dB | 16.0 dB | 16.0 dB | 31.5 dB |
| 10 | 8 dB | 31.5 dB | 32.8 dB | 43.2 dB |

Threshold (output 1 dB below the simple formula): 8.8, 9.4 and 10.7 dB CNR for β = 2, 5 and 10.

![FM threshold](img/fm_threshold.png)
![FM clicks](img/fm_clicks.png)

- Results above threshold read about 0.2 dB high, mostly because the audio filter starts to cut just below W, where FM
  noise is strongest (0.17 dB in the tests, computed from the filter's response).
- The click model is approximate: up to 0.6 dB off for β = 2 and 5, and up to 1.3 dB for β = 10 near threshold. That
  last gap was not investigated.
- The click rate itself, counted directly on a noisy carrier, agrees with Rice's formula.

## Phase 4: QPSK waveform and synchronization

The core of the project. Add one block at a time, each error-free without noise before the next.

1. RRC pulse shaping (β = 0.35, 4 samples per symbol) and matched filter; constellation and eye diagram.
2. Coarse frequency estimate: FFT peak of `x⁴`, at four times the offset.
3. Timing recovery: Gardner detector with a cubic interpolator.
4. Carrier recovery: decision-directed PLL, gains derived from loop bandwidth and damping.
5. Frame sync on a known preamble, which also resolves the 90° phase ambiguity.

The timing and carrier loops are feedback loops, so they need a Python loop per symbol and will be the slow part.
Measure first; if sweeps take too long, ask before adding numba.

Done when:
- With ideal sync, the RRC link still matches the Phase 1 theory curve.
- Each loop locks onto injected frequency, phase and timing offsets.
- Implementation loss of the full receiver (dB from theory at BER 1e-3) is measured and reported. Target: under 0.5 dB.

Result: all met. Random delay, phase and frequency (within ±5% of the symbol rate) in every frame of 10,000 symbols,
seed 1, at least about 100 frames and 1000 errors per point:

| Eb/N0 | Theory | Ideal sync | Full receiver | Loss (95% interval) |
|---|---|---|---|---|
| 8 dB | 1.91e-4 | 1.88e-4 | 2.43e-4 | 0.16 dB (0.12 to 0.20) |
| 7 dB | 7.73e-4 | 7.85e-4 | 8.86e-4 | 0.11 dB (0.07 to 0.15) |
| 4 dB | 1.25e-2 | 1.26e-2 | 1.40e-2 | 0.17 dB (0.15 to 0.19) |
| 1 dB | 5.63e-2 | 5.67e-2 | 7.18e-2 | 0.71 dB |
| 0 dB | 7.87e-2 | 7.88e-2 | 1.77e-1 | 3.66 dB |

![Receiver stages](img/qpsk_stages.png)
![Loops locking](img/qpsk_loops.png)
![Eye diagram](img/qpsk_eye.png)
![Synchronization loss](img/qpsk_sync_loss.png)

- **Where the loss comes from:** jitter in the two loops. Narrowing both from Bn T = 0.01 to 0.003 cuts it to about
  0.05 dB, at the price of slower locking (tested with a lead-in four times longer).
- **Below about 2 dB the carrier loop slips** a quarter turn mid-frame, and every later bit pair is rotated. At 0 dB this
  hit 52 of 200 frames; frequency and frame sync were right in all of them. No intervals are given there, because slip
  errors come in bursts. Pilots or differential coding would fix it.
- **Acquisition:** no failures in 8000 short frames at 4 and 7 dB.
- **Not charged to Eb:** the energy of the 1024-symbol lead-in and the 64-symbol preamble.
- **Speed:** about 0.06 s per 10,000-symbol frame in plain Python, so numba is not needed.

## Phase 5: remaining impairments and the BER study

| Impairment | Model | Check |
|---|---|---|
| Rayleigh fading | `h ~ CN(0,1)` | `Pb = ½(1 − sqrt(g/(1+g)))`, `g` = mean Eb/N0, known channel |
| Rician fading | K-factor | tends to AWGN for large K, equals Rayleigh for K = 0 |
| Multipath | short FIR | visible ISI; error floor without an equalizer |
| Timing and clock offset | fractional delay, resampling | timing loop tracks it |
| Phase noise | random-walk phase | loop-bandwidth trade-off |
| IQ imbalance, DC offset | gain and phase mismatch, constant | measured image rejection and carrier leak |
| ADC quantization | clip, then round to N bits | SQNR against `6.02 N + 1.76 dB − backoff` |

Errors inside one fade are correlated, so Wilson intervals are only valid with an independent fade per symbol. For block
fading, count fades, not bits.

Figures: AWGN against Rayleigh; phase-error family; ideal against real sync; BER against ADC bits.

Result: every impairment is checked on its own against a formula, and all of them together through the full receiver.
`examples/channel_study.py` (seed 1) makes these figures; the other two came with Phases 1 and 4.

![Fading](img/fading.png)
![Multipath](img/multipath.png)
![Phase noise](img/phase_noise.png)
![ADC bits](img/adc_bits.png)

- **Fading:** Rayleigh at 30 dB gives 2.53e-4 (1010 errors; theory 2.50e-4), worse than no fading at 8 dB. Rician theory
  is an exact integral, equal to Rayleigh at K = 0 and to AWGN for large K. The last Rician points rest on 3 to 30
  errors each.
- **Multipath:** an exact average over the interfering symbols. Echoes of 0.6 and 0.5 outweigh the direct path, and more
  power makes it worse: 1.54e-1 at 6 dB, 1.78e-1 at 12 dB, heading for 1/4.
- **Phase noise:** linear loop theory finds the best bandwidth. Outside the useful range the loop slips by quarter turns
  and theory does not apply. Undoing the slips brings the BER at Bn T = 0.1 from 8.9e-2 to 1.9e-3 (theory 1.4e-3).
  Intervals are not meaningful for points with slips.
- **ADC (8 dB, ideal sync):** 4 bits cost 0.22 dB, 5 bits 0.04 dB. Treating rounding as noise works from 3 bits up; at
  1 and 2 bits it is too pessimistic.
- **SQNR:** `6.02 N + 1.76 dB − backoff` is off by up to 0.6 dB when a sine spans few steps. With the exact Bessel
  correction it holds to 0.05 dB.

Loss of the full receiver at 7 dB (4 million bits each, at least 3600 errors, re-measured in Phase 6):

| Impairment | Loss | 95% interval |
|---|---|---|
| None | 0.13 dB | 0.11 to 0.16 |
| Clock 50 ppm | 0.15 dB | 0.13 to 0.18 |
| ADC, 6 bits | 0.14 dB | 0.11 to 0.16 |
| IQ imbalance, 0.5 dB and 3° | 0.18 dB | 0.15 to 0.20 |
| Phase noise, linewidth 1e-5 of the symbol rate | 0.19 dB | 0.16 to 0.22 |
| DC offset, 0.02 (4% of the signal's rms) | 0.21 dB | 0.19 to 0.24 |
| ADC, 4 bits | 0.31 dB | 0.28 to 0.33 |
| All of the above, with 6 bits | 0.30 dB | 0.28 to 0.33 |

Not covered: the full receiver in fading or multipath, which needs channel estimation and an equalizer, and slow
fading, where fades must be counted instead of bits.

## Phase 6: README, CI and cross-check with sdr-web

- README: pitch, quick start, figures, a measured-against-theory table, limitations.
- GitHub Actions: ruff and fast tests on each push.
- Compare with sdr-web on the same settings. The random generators differ, so compare BER within intervals, not samples;
  deterministic parts (RRC taps, theory curves) can be compared numerically.

Result: done. `tools/sdr_web_reference.mjs` runs sdr-web's unmodified code in Node and stores its results, so the tests
in `tests/test_sdr_web.py` need neither. Python uses 2 million bits per case and sdr-web 8 million (4 million for
phase error, fading, multipath and the 2-bit ADC), seed 1 on both sides:

| Case | Python (errors) | sdr-web (errors) | z |
|---|---|---|---|
| AWGN, 7 dB | 7.67e-4 (1533) | 7.71e-4 (6169) | -0.2 |
| 20° phase error, 7 dB | 1.463e-2 (29262) | 1.468e-2 (58705) | -0.4 |
| Rayleigh, 15 dB | 7.69e-3 (15382) | 7.70e-3 (30812) | -0.2 |
| Rician, K = 10 dB, 9 dB | 1.32e-3 (2634) | 1.40e-3 (5599) | -2.6 |
| Echo of 0.4, 9 dB | 6.66e-3 (13312) | 6.70e-3 (26812) | -0.7 |
| 2-bit ADC, 7 dB | 5.50e-3 (10993) | 5.46e-3 (21829) | +0.6 |
| 4-bit ADC, 7 dB | 9.96e-4 (1992) | 9.62e-4 (7698) | +1.4 |
| Full receiver, 7 dB | 9.04e-4 (1808) | 9.17e-4 (7338) | -0.6 |
| Same, linewidth 5e-5 | 1.28e-3 (2568) | 1.30e-3 (10424) | -0.7 |

- **Rician** is the largest gap. It is chance: 40 other seeds of the Python link give 55,346 errors for 55,375 expected.
- RRC taps agree to 1e-12 and theory curves to 1e-6. This receiver decodes a 12 dB transmission made by sdr-web, with
  frequency, timing and phase offsets, without errors.
- Output SNR agrees within 0.03 dB for coherent AM, 0.06 dB for FM and 0.23 dB for the envelope detector, where only
  this project filters before detection.
- **Different conventions:** sdr-web states the AM γ relative to the carrier, this project relative to all signal power
  (1.2 dB apart at μ = 0.8). It also scales multipath taps to unit energy. The tests convert both.

A review of the earlier phases found three bugs, now fixed and tested:
- The receiver only worked near unit level, because the loops assume Es = 1. It now estimates the level first, using the
  empty part of the band to remove the noise power and skipping quiet space around the frame.
- `multipath` crashed if an echo arrived after the signal had ended.
- The receiver crashed on pure silence.

Figures and numbers from the full receiver were measured again. Only 0 dB moved noticeably (3.35 to 3.66 dB), where the
result depends on how many frames slip.

## Phase 7: website that runs this package in the browser

A static site in `site/` with the look of sdr-web. The two DSP implementations stay independent: this one runs `sdrsim`
itself, built from `src/`, in Pyodide.

Build:
1. `tools/build_site.py`: wheel from `src/`, pinned Pyodide files checked against their SHA-256, saved example results.
2. `site/py/bridge.py`: settings in, arrays and counts out. It only calls `sdrsim`.
3. A module worker that runs Python, so the page never freezes. Stop waits briefly for the current point, then restarts
   Python and keeps the finished points.
4. Pages: Home, Live lab, BER, Results, How it works. Text, figures and a saved example show before Python loads.
5. `tools/check_site.mjs`: browser tests over the DevTools protocol. `pages.yml`: build, check, deploy.

Done when:
- The same settings and seed give the same error counts in the browser and on the desktop, and any other difference is
  explained.
- Every page works with the keyboard, at 375 px, in light and dark, and on a slow connection.
- Load time is measured and reported.

Pyodide is served from the site rather than a CDN, so the site makes no third-party requests, as sdr-web promises.

Result: all met in headless Chrome, with Pyodide 314.0.8 (Python 3.14, NumPy 2.4.6) against desktop Python 3.13 and
NumPy 2.5.5.

- **Same numbers:** 37 runs (lab and BER, seeds 1 to 9) gave equal error counts, 181,095 errors in 8,412,000 bits. Of the
  other numbers, 128 of about 122,700 differ, by at most 7e-14 relative: the two builds round the last digit of sums and
  math functions differently.
- **Load time** of the Live lab until Python is ready, median of 3, on a local server that limits speed and compresses
  like GitHub Pages. 9.5 MB are sent the first time.

| Connection | First visit | Next page |
|---|---|---|
| No limit | 2.9 s | 2.8 s |
| 50 Mbit/s, 20 ms | 4.4 s | 2.7 s |
| 10 Mbit/s, 40 ms | 10.5 s | 2.7 s |
| 1.6 Mbit/s, 150 ms (one run) | 53 s | |

- On the slowest one, text shows after 0.6 s and the saved example after 2.6 s.
- **Responsive:** the longest pause between frames was 51 ms, with Python loading and running.
- **Bug found in `welch`:** it made a view of every window offset, 3.3 GB for the FM lab, which 32-bit Python can't
  address. It now indexes only the windows it uses, with identical results.
- **Pyodide falls back to a public CDN** when a file is missing. `site/js/worker.js` turns that off.

Not checked: Firefox, Safari, real phones and screen readers, or the speed of GitHub Pages itself.

## Phase 8: website redesign

Same pages and same Python, with a clearer layout. The site still looks related to sdr-web (header, title font, colors),
but no longer matches it page for page.

Ideas taken from public references, as patterns only: thin lines instead of boxes and one accent color (Linear and
Tinybird on Refero Styles), key numbers in a strip with a compact settings panel (Coinbase and Airtable on Mobbin),
instrument scales (car dashboards on Cosmos), and lines that draw in (Revolut on 60fps). Awwwards could not be read.

Build:
1. A scale that shows a measurement, its 95% interval and theory together. BER on a log scale, output SNR in dB.
2. One framed layout for every page. In the lab, results start near the top and Run stays in view.
3. BER page: the same strip for the latest point, and a marker on the point being measured.
4. Home: one constellation that steps through the receiver, first with a saved frame, then with your own run.
5. Motion: dots move from stage to stage and lines draw in. Off when the visitor asks for reduced motion.

Rules:
- Numbers never count up, because that would show values nobody measured.
- Moving dots are drawn between two measured positions of the same symbol, and stop on the measured ones.
- No new dependencies and no change to `src/`.

Done when every Phase 7 browser test still passes, plus tests for the scale, the stage player and reduced motion.

Measured (headless Chrome):
- Same settings and seed in the browser and in desktop Python: 37 runs, 181,095 errors in 8,412,000 bits (seeds as in
  `tools/check_site.mjs`), every count equal.
- The marks on the scale were read back from the drawing and match the measurement, the interval and theory within 2%
  (of the value in dB, or of the BER exponent). Zero errors show only the bound, and a slipped frame shows no interval.
- Contrast is at least WCAG AA in both themes, nothing scrolls sideways at 375 px, and the lab works by keyboard.
- On a 1.6 Mbit/s connection the text appears in about 1 s, the saved example in 2.4 to 2.9 s and Python in 53 to
  54 s (four runs). At 50 Mbit/s Python is ready in 4.7 s (one run).

Fixed on the way: the dots of the first two stages were 4 symbols away from the last two, so the same dot was not the
same symbol. `site/py/bridge.py` had added a filter delay that `matched_filter` already removes. Counts were not affected.

Not verified: Firefox, Safari, real phones, and screen readers.

## Phase 9: a home page for newcomers, and a warmer theme

The home page is for two readers: someone who has never heard of SDR, and an engineer with 30 seconds.

Build, in `site/` only:
1. Home, in this order: hero, what an SDR is, follow a message, what the constellation shows, measured against theory,
   what to explore, how it was built. BER, SNR, dB and Eb/N0 are explained where each first appears.
2. Theme: deep blue-slate and warm off-white, larger text, softer corners. Cyan stays the main accent, with apricot as a
   second one, used sparingly. Plots take their series colors from the same tokens, with their own steps in each theme.
3. One wave in the hero, clean, then noisy, then clean. It draws once, and stays still for reduced motion. It is
   decoration, not data.

Rules:
- Every number on the home page is in this file. Two are rounded for newcomers and say so, with the exact value beside
  them: "about 8 bits in 10,000" is 7.73e-4, and "about 3% less power" is 0.11 dB (2.5%).
- The saved run on the home page is one frame at 6 dB with seed 1: 15 errors in 4,000 bits, 95% interval 2.3e-3 to
  6.2e-3. It has 0.02 cycles per symbol of frequency offset, 40° of phase, 0.3 symbols of delay and phase noise.
- Apricot must stay clearly different from the amber of warnings, also for color-blind readers.
- No new dependencies and no change to `src/`.

Done when every existing test passes, plus tests for the order of the sections, the links of each step, the wave, and
the distance between colors in both themes.

Measured (distances are OKLab times 100, with color blindness simulated at full severity):

| Pair | Theme | Full vision | Protan | Deutan | Tritan |
|---|---|---|---|---|---|
| Apricot and warning amber | dark | 17.7 | 18.7 | 15.7 | 16.0 |
| Apricot and warning amber | light | 17.6 | 12.5 | 16.4 | 18.2 |

- The first choice of apricot and amber was only 4.2 apart in dark and 9.0 in light, so both colors were changed.
- Every pair of plot colors is at least 10 apart in every kind of vision. The old violet was 1.4 from the blue for
  deutan readers, and the old red 4.8 from the orange, so violet became a neutral and the red changed.
- On a 375 by 812 px screen the whole constellation is on the first screen. Nothing scrolls sideways.
- Browser and desktop Python still give equal counts: 37 runs, 181,095 errors in 8,412,000 bits.

Not verified: Firefox, Safari, real phones, and screen readers. The figures on the results page keep their white
background in the dark theme, because they are the committed images.

## Checked before planning

A throwaway numpy prototype confirmed the noise conventions and formulas above (seed 1, 4 million bits per BER point):

| Check | Simulated | Theory |
|---|---|---|
| QPSK at 7 dB, one sample per symbol | 7.70e-4 | 7.73e-4 |
| QPSK at 7 dB, RRC and matched filter | 7.70e-4 | 7.73e-4 |
| QPSK at 7 dB, 15° phase error | 6.30e-3 | 6.32e-3 |
| QPSK at 10 dB, Rayleigh | 2.32e-2 | 2.33e-2 |
| DSB-SC, γ = 30 dB | 30.0 dB | 30.0 dB |
| DSB-LC, μ = 0.8, γ = 30 dB, envelope | 23.6 dB | 23.8 dB |
| FM, β = 5, γ = 25 dB (14 dB CNR) | 40.8 dB | 40.7 dB |
| FM, β = 5, γ = 20 dB (9 dB CNR, below threshold) | 33.4 dB | formula gives 35.7 dB |
| Same, without the IF filter | 20.5 dB | |

One BER point took about 0.2 s without pulse shaping, so AWGN sweeps down to about 1e-5 are practical.

## Out of scope for now

16-QAM and 8-PSK, coding, OFDM, equalizers and fixed-point receivers (sdr-web has all of these); real IQ recordings,
which would be the most interesting extension because sdr-web doesn't have them.
