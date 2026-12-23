"""Print the desktop results of the runs that tools/check_site.mjs repeats in a browser."""

import json

from build_site import EXAMPLES, call, load_bridge

EVERYTHING = {
    "frequency": 0.02, "phase_deg": 40, "delay": 0.3, "linewidth": 1e-5, "clock_ppm": 50,
    "echo": 0.1, "echo_delay": 4, "iq_gain_db": 0.5, "iq_phase_deg": 3, "dc": 0.02, "adc_bits": 6,
}  # fmt: skip
ANALOG = {"linewidth": 5, "iq_gain_db": 1, "iq_phase_deg": 5, "dc": 0.05, "adc_bits": 6}
QPSK, AM, FM = EXAMPLES["qpsk"], EXAMPLES["am"], EXAMPLES["fm"]
LAB = [
    QPSK,
    {**QPSK, "seed": 7, "ebn0_db": 0},
    {**QPSK, **EVERYTHING, "seed": 2},
    AM,
    {**AM, **ANALOG, "kind": "sc", "seed": 3, "gamma_db": 5},
    FM,
    {**FM, **ANALOG, "echo": 0.3, "echo_delay": 10, "beta": 10, "seed": 4, "cnr_db": 7},
]
BER = {"awgn": 0, "phase": 10, "rician": 5, "echo": 0.4, "adc": 3, "modem": 0}


def cases() -> list[tuple[str, dict]]:
    out = [("run_lab", s) for s in LAB]
    for case, value in BER.items():
        bits = 100_000 if case == "modem" else 400_000
        s = {"case": case, "value": value, "target_errors": 10**9, "max_bits": bits}
        out += [
            ("ber_point", {**s, "ebn0_db": db, "seed": seed}) for db in (3, 7) for seed in (1, 9)
        ]
        out.append(("ber_theory", {**s, "start": 0, "stop": 12}))
    return out


if __name__ == "__main__":
    bridge = load_bridge()
    print(
        json.dumps([{"name": n, "settings": s, "result": call(bridge, n, s)} for n, s in cases()])
    )
