# CLAUDE.md

## Project

A software-defined radio in simulation, as a Python library: AM, FM and QPSK modulators and demodulators, a channel
with noise and impairments, and Monte Carlo BER curves plotted against theory. No radio hardware.

**Status:** all planned phases (0 to 9) are done. The equations, pass limits and measured results are in
[docs/PLAN.md](docs/PLAN.md). Anything new, such as real IQ recordings, needs its own phase there first.

**Relation to [sdr-web](https://github.com/Hopexist/sdr-web):** that repo is the finished browser version (plain JS, live
site). This one is the Python reference: vectorized, scriptable, with publication-quality figures. The two DSP
implementations are independent, so agreement between them is evidence that both are right; don't port sdr-web's DSP.

**The website in `site/`** is related to sdr-web in look and reuses some of its CSS and UI code, but it runs this Python
package in the browser with Pyodide. It never contains DSP: not in JavaScript, and not as a second Python copy.

## Goals, in order

1. **Correct:** every curve agrees with a closed-form result, or the plan says why none exists.
2. **Clear:** the code teaches the DSP. This is a learning and portfolio project by an EE student.
3. **Reproducible:** one command and one seed regenerate each figure.

## Working style

- One phase at a time: explain the idea and the math briefly, show a short plan, wait for "go", build it test-first,
  commit, then stop and report what was measured.
- Never report a BER, SNR or timing number that was not measured. State the seed and the error count with it.
- Say plainly what was not verified.
- Ask before adding a dependency or going beyond the current phase.

## Stack

- Python 3.11+, managed with `uv`. Runtime: numpy, matplotlib. Dev: pytest, ruff, scipy.
- Website only: Pyodide, pinned by version and checksum in `tools/build_site.py` and served from the site itself. Plain
  HTML, CSS and JS, no build framework and no npm packages.
- **scipy is a test reference only.** Filters, RRC taps, Welch PSD and sync loops in `src/` are written from scratch.
  `numpy.fft` is allowed (the FFT from scratch lives in fft-lab).

## Commands

```
uv sync                                  # install
uv run pytest -q                         # fast tests, before every commit
uv run pytest -q -m slow                 # long Monte Carlo checks, before closing a phase
uv run ruff check .                      # lint
uv run python examples/ber_qpsk.py       # regenerate one script's figures into docs/img/
uv run python tools/build_site.py        # build the website into _site/
node tools/check_site.mjs                # browser tests of _site/, with Chrome and no npm packages
```

## Layout

```
src/sdrsim/
  signal.py     dB conversions, power, Eb/N0 -> Es/N0 -> per-sample SNR (the only place this is done)
  filters.py    windowed-sinc lowpass, RRC taps, FIR with delay removal
  spectrum.py   Welch PSD
  analog/       am.py, fm.py
  digital/      qpsk.py (map/demap, shaping), sync.py (CFO, timing, carrier, frame),
                modem.py (frame format, complete transmitter and receiver)
  channel.py    one function per impairment, plus Channel([...]) to chain them
  theory.py     closed-form BER and output SNR
  ber.py        Monte Carlo harness, stop rules, Wilson intervals
  plotting.py   the only module that imports matplotlib
examples/       one script per figure
tests/
site/           the website; site/py/bridge.py is the only Python in it, and only calls sdrsim
tools/          website build and browser tests, sdr-web reference results
tests/data/     results of sdr-web, made by tools/sdr_web_reference.mjs (needs Node and a clone)
docs/           PLAN.md, img/
```

## Conventions (most SDR bugs come from breaking one of these)

1. Signals are 1-D `complex128` complex baseband at an explicit `fs` in Hz. Real passband signals are never simulated.
2. Symbols have average energy Es = 1. Pulses have unit energy, `sum(g**2) == 1`.
3. AWGN for digital links: total complex variance per sample is `N0 = 1/(Es/N0)`, half on each of I and Q, whatever the
   samples per symbol. For QPSK `Es/N0 = 2 Eb/N0`.
4. Analog SNR uses `gamma = P / (Nc W)`: P is mean power of the complex signal, Nc its noise density (`variance / fs`), W
   the message bandwidth. Label any "CNR in Carson bandwidth" as such.
5. Every random function takes a `numpy.random.Generator` as `rng`. Never call `np.random.*` globally.
6. Filters return a signal aligned with their input, or return the delay. Never leave it implicit.
7. Gray QPSK: bit 0 -> +, bit 1 -> -; first bit on I, second on Q.
8. Public functions have type hints and a docstring giving units and the equation used.
9. DSP modules never plot, print or read files.
10. The website shows only numbers that Python measured, each BER with its seed and error count.

## Testing rules

- Get zero errors with no noise before measuring a BER.
- Check each impairment alone before combining them: when off it returns its input unchanged.
- Statistical tests use fixed seeds and a tolerance derived from the sample size. A set of 95% intervals will miss
  theory about 1 time in 20, so use wider corrected intervals or one pooled test for a whole curve.
- Never loosen a tolerance or change a seed to make a test pass. Find the cause first.

## Plots

- BER on a log axis against Eb/N0 in dB: theory as a line, simulation as markers with 95% intervals.
- Points with no errors are drawn as upper bounds, never as zero.
- Legend for two or more series, units on every axis, colors that stay distinct for color-blind readers.
- Look at every regenerated figure before committing it.

## Plugins and skills to use when available

Carried over from filterlab and spice-lite. Use what the session has, never pretend to have used one that is missing, and
name the ones used in each phase report.

| When | Use | If missing |
|---|---|---|
| Starting a phase | superpowers: brainstorming, writing-plans | write a short plan in chat |
| Any DSP change | superpowers: TDD, verification-before-completion | test first, by hand |
| Figures | dataviz, data:create-viz | the Plots section above |
| BER statistics | data:statistical-analysis, data:validate-data | the Testing rules above |
| Signal-flow figures | diagram-design | plain Mermaid in the README |
| Finding callers, impact | graphify | grep |
| Closing a phase | code-review, simplify; ecc, agent-skills | review the diff by hand |

The UI skills from the web projects (impeccable, ui-ux-pro-max, animate, taste-skill) apply to `site/` only.

## Git

- Small commits with imperative messages, tests green before each one.
- Don't commit `.venv/`, `_site/`, Pyodide, caches or raw sweep output. Figures in `docs/img/` are committed.
- No pull requests unless asked.
