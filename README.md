# Software-defined radio in simulation

[![tests](https://github.com/Hopexist/Software-defined-radio-in-simulation/actions/workflows/tests.yml/badge.svg)](https://github.com/Hopexist/Software-defined-radio-in-simulation/actions/workflows/tests.yml)
[![website](https://github.com/Hopexist/Software-defined-radio-in-simulation/actions/workflows/pages.yml/badge.svg?branch=main)](https://github.com/Hopexist/Software-defined-radio-in-simulation/actions/workflows/pages.yml)

AM, FM and QPSK radios in Python, a channel that damages the signal the way real ones do, and bit error rate (BER)
curves checked against theory. The filters, modulators and synchronization loops are written from scratch in NumPy.
There is no radio hardware.

In a software-defined radio, a program does the work that circuits do in an ordinary one. This project simulates the
whole link: it turns bits into a signal, adds noise and other faults, and recovers the bits.

**Live site:** <https://hopexist.github.io/Software-defined-radio-in-simulation/> runs this package in your browser. New
to radio? The home page explains the ideas in plain words.

![QPSK receiver, stage by stage](docs/img/qpsk_stages.png)

*One QPSK frame with a frequency offset, half a symbol of delay and a phase error, as each receiver stage fixes it.
Each dot is one symbol, which carries two bits.*

## Quick start

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest -q
uv run python examples/ber_qpsk.py
```

Each script in `examples/` prints its numbers and saves its figures to `docs/img/`, always with the same seed.

| Script | What it shows |
|---|---|
| `ber_qpsk.py` | QPSK in noise, with and without a phase error |
| `am_demod.py` | Coherent and envelope detectors, over-modulation |
| `fm_threshold.py` | The FM threshold, and the clicks that cause it |
| `qpsk_receiver.py` | The full receiver, and what synchronization costs |
| `channel_study.py` | Fading, multipath, phase noise, ADC bits and front-end faults |

To send bits through the whole radio yourself:

```python
import numpy as np
from sdrsim import channel
from sdrsim.digital.modem import Modem
from sdrsim.signal import ebn0_to_esn0_db, noise_variance

rng = np.random.default_rng(1)
modem = Modem()
bits = rng.integers(0, 2, 10_000)

x = modem.transmit(bits)
x = channel.frequency_offset(x, 0.03, modem.sps)  # 3% of the symbol rate
x = channel.awgn(x, noise_variance(ebn0_to_esn0_db(7.0, bits_per_symbol=2)), rng)

received = modem.receive(x, len(bits))
print(np.count_nonzero(received.bits != bits), "errors in", len(bits), "bits")
```

## How it works

```mermaid
flowchart LR
    subgraph Transmitter
        A[Bits] --> B[Gray QPSK map] --> C[RRC pulse shaping]
    end
    subgraph Channel
        C --> D[Fading, echoes] --> E[Clock, frequency, phase] --> F[Noise] --> G[IQ, DC, ADC]
    end
    subgraph Receiver
        G --> H[Level and frequency] --> I[Matched filter] --> J[Timing loop] --> K[Carrier loop] --> L[Frame sync] --> M[Bits]
    end
```

Signals are complex baseband samples. AM and FM use the same channel with their own modulators and detectors.

## Results

All with seed 1. BER rows give the number of errors counted.

- **BER** is the share of bits received wrongly: 7.73e-4 is about 8 in 10,000.
- **dB** is a ratio on a log scale: 10 dB is ten times, 20 dB a hundred times.
  - For SNR and Eb/N0 (the energy per bit against the noise), higher is cleaner.
  - For a loss or cost, like the 0.11 dB that synchronization costs, lower is better.

| Case | Simulated | Theory |
|---|---|---|
| QPSK, 7 dB | 7.73e-4 (464 errors) | 7.73e-4 |
| QPSK, 10° phase error, 7 dB | 2.72e-3 (543 errors) | 2.62e-3 |
| QPSK, Rayleigh fading, 30 dB | 2.53e-4 (1010 errors) | 2.50e-4 |
| QPSK, 4-bit ADC, 8 dB | 2.66e-4 (1010 errors) | 2.61e-4 (rounding as noise) |
| DSB-SC AM, γ = 10 dB | 10.06 dB output SNR | 10.00 dB |
| FM, β = 5, 20 dB CNR | 46.7 dB output SNR | 46.5 dB |

**Fading costs far more than noise.** With Rayleigh fading, 30 dB does slightly worse than 8 dB without it.

![BER in fading](docs/img/fading.png)

**Real synchronization costs little.** The full receiver finds frequency, timing, phase and frame by itself and loses
0.11 dB at 7 dB (95% interval 0.07 to 0.15).

![Cost of synchronization](docs/img/qpsk_sync_loss.png)

**QPSK needs few ADC bits.** At 8 dB, 4 bits cost 0.22 dB and 5 bits cost 0.04 dB.

![BER against ADC bits](docs/img/adc_bits.png)

**FM falls off a cliff.** Below about 10 dB CNR, phase clicks take over and the usual formula no longer holds.

![FM threshold](docs/img/fm_threshold.png)

[docs/PLAN.md](docs/PLAN.md) has every measurement, the equations and the effects that needed explaining.

## Why trust it

- **Theory:** each modulation and impairment is tested against a formula, with tolerances set by the number of errors
  counted.
- **A second implementation:** [sdr-web](https://github.com/Hopexist/sdr-web) is a separate JavaScript version of the
  same radio. Its results are stored here and compared in the tests:
  - Filter taps and theory curves match numerically.
  - Error rates agree in nine cases, including both full receivers in phase noise.
  - This receiver decodes a noisy transmission made by sdr-web without errors.
- **Reproducibility:** fixed seeds, and automatic tests on every push.

## Website

[![The live lab after a QPSK run: 15 errors in 4,000 bits at 6 dB, with the measurement and theory on one scale, and four constellations](docs/website.png)](https://hopexist.github.io/Software-defined-radio-in-simulation/lab.html)

*The live lab after one run with seed 1: 15 errors in 4,000 bits.*

`site/` is a static site that loads this package into the browser with [Pyodide](https://pyodide.org/):

- **[Home](https://hopexist.github.io/Software-defined-radio-in-simulation/):** what an SDR is, and one message followed
  through the receiver.
- **[Live lab](https://hopexist.github.io/Software-defined-radio-in-simulation/lab.html):** damage an AM, FM or QPSK
  signal and see what the receiver gets back.
- **[BER](https://hopexist.github.io/Software-defined-radio-in-simulation/ber.html):** measure error rates against
  theory, with 95% intervals.
- **[Results](https://hopexist.github.io/Software-defined-radio-in-simulation/results.html):** every figure in this
  repository, explained.
- **[How it works](https://hopexist.github.io/Software-defined-radio-in-simulation/how.html):** each stage in plain words,
  with links to its code.

JavaScript only draws; every measurement comes from `sdrsim`. With the same seed and settings, error counts match desktop
Python exactly. There are no trackers, and nothing you enter is sent anywhere. It has been tested in Chrome only.

To build and test it yourself:

```
uv run python tools/build_site.py
uv run python -m http.server --directory _site
node tools/check_site.mjs          # browser tests: needs Node 22 and Chrome
```

## Limitations

- The receiver has no equalizer or channel estimation, so fading and multipath are studied without the full receiver.
- Below about 2 dB the carrier loop slips and the full receiver fails. Pilots or differential coding would fix this.
- The energy of the training symbols at the start of each frame isn't counted in Eb/N0.
- The FM click model is up to 1.3 dB too optimistic for β = 10 near the threshold. I haven't found out why.
- Everything is floating point apart from the ADC, and nothing has been tested on real recordings.

## Development

```
uv run ruff check .
uv run pytest -q               # fast tests
uv run pytest -q -m slow       # long Monte Carlo checks
```

`tools/sdr_web_reference.mjs` regenerates the sdr-web results. It needs Node and a clone of that repository.

## License

MIT, see [LICENSE](LICENSE).
