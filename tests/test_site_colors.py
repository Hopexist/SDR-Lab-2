"""The website's colors: enough contrast, and different enough to tell apart, also when color-blind.

Distances are Euclidean in OKLab, times 100, where about 2 is just visible. Color blindness is
simulated with the matrices of Machado, Oliveira and Fernandes (2009) at full severity.
"""

import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

CSS = (Path(__file__).parents[1] / "site" / "css" / "style.css").read_text(encoding="utf-8")
VISION = {
    "normal": np.eye(3),
    "protan": [
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ],
    "deutan": [
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ],
    "tritan": [
        [1.255528, -0.076749, -0.178779],
        [-0.078411, 0.930809, 0.147602],
        [0.004733, 0.691367, 0.303900],
    ],
}
LMS = [
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
]
OKLAB = [
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
]


def tokens(block):
    return dict(re.findall(r"--([\w-]+): (#[0-9a-f]{6})", block))


def themes():
    dark = re.search(r"^:root \{.*?^\}", CSS, re.S | re.M)[0]
    system = re.search(r':root:not\(\[data-theme="dark"\]\) \{.*?\n  \}', CSS, re.S)[0]
    chosen = re.search(r'^:root\[data-theme="light"\] \{.*?^\}', CSS, re.S | re.M)[0]
    return tokens(dark), tokens(system), tokens(chosen)


DARK, LIGHT, LIGHT_CHOSEN = themes()
BOTH = pytest.mark.parametrize("theme", [DARK, LIGHT], ids=["dark", "light"])


def linear(color):
    v = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def contrast(a, b):
    lo, hi = sorted(float(linear(c) @ [0.2126, 0.7152, 0.0722]) for c in (a, b))
    return (hi + 0.05) / (lo + 0.05)


def distance(a, b, vision):
    lab = [OKLAB @ np.cbrt(LMS @ np.clip(VISION[vision] @ linear(c), 0, 1)) for c in (a, b)]
    return 100 * float(np.linalg.norm(lab[0] - lab[1]))


def test_the_distance_agrees_with_known_values():
    # White and black are 1 apart in OKLab lightness, and red in OKLab is (0.628, 0.225, 0.126).
    assert distance("#ffffff", "#000000", "normal") == pytest.approx(100, abs=0.01)
    red = 100 * np.hypot(np.hypot(0.62796, 0.22486), 0.12585)
    assert distance("#ff0000", "#000000", "normal") == pytest.approx(red, abs=0.01)


def test_the_light_theme_is_the_same_whether_chosen_or_followed():
    assert LIGHT == LIGHT_CHOSEN
    assert LIGHT.keys() <= DARK.keys()


@BOTH
def test_the_warm_accent_does_not_look_like_a_warning(theme):
    assert distance(theme["warm"], theme["warn"], "normal") > 15
    for vision in ("protan", "deutan", "tritan"):
        assert distance(theme["warm"], theme["warn"], vision) > 10, vision


@BOTH
def test_plot_colors_stay_distinct(theme):
    series = [theme[k] for k in ("theory", "measured", "bursts", "wrong")]
    # Every pair, not only neighbors: any two of these can meet in one plot.
    for a, b in [*combinations(series, 2), (theme["dot"], theme["wrong"])]:
        for vision in VISION:
            assert distance(a, b, vision) > 10, (a, b, vision)
    for color in (*series, theme["dot"], theme["warm"]):
        assert contrast(color, theme["plot-bg"]) >= 3, color


@BOTH
def test_text_meets_wcag_aa_on_every_background(theme):
    for text in ("fg", "muted", "accent", "ok", "warn", "err"):
        for back in ("bg", "surface", "surface-2"):
            assert contrast(theme[text], theme[back]) >= 4.5, (text, back)
    assert contrast(theme["on-accent"], theme["accent"]) >= 4.5
