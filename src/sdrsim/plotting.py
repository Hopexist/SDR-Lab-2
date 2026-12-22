"""Figures. The only module that imports matplotlib."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from sdrsim.ber import BerPoint

INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
# At most three series: these three stay distinct under every pairing for color-blind readers.
SERIES = ("#257de0", "#f47230", "#00b894")
MARKERS = ("o", "s", "D")


@dataclass(frozen=True)
class BerCurve:
    """One configuration: simulated points and the theory function of Eb/N0 in dB."""

    label: str
    points: Sequence[BerPoint]
    theory: Callable[[np.ndarray], np.ndarray]


def ber_figure(curves: Sequence[BerCurve], title: str) -> Figure:
    """BER against Eb/N0: theory as lines, simulation as markers with 95% intervals.

    A point with no errors is drawn as a downward triangle at its upper bound, never as zero.
    """
    if not 1 <= len(curves) <= len(SERIES):
        raise ValueError(f"can plot 1 to {len(SERIES)} curves, got {len(curves)}")
    fig = Figure(figsize=(7.5, 5.2), layout="constrained", facecolor="white")
    ax = fig.add_subplot()
    ax.set_yscale("log")
    for curve, color, marker in zip(curves, SERIES, MARKERS, strict=False):
        db = [p.ebn0_db for p in curve.points]
        x = np.linspace(min(db), max(db), 200)
        y = curve.theory(x)
        ax.plot(x, y, color=color, lw=2, zorder=2)
        ax.annotate(
            curve.label, (x[-1], y[-1]), (10, 0), textcoords="offset points", va="center", color=INK
        )
        seen = [p for p in curve.points if p.errors]
        if seen:
            rate = np.array([p.ber for p in seen])
            low, high = np.array([p.interval for p in seen]).T
            ax.errorbar(
                [p.ebn0_db for p in seen],
                rate,
                yerr=[rate - low, high - rate],
                fmt=marker,
                color=color,
                ms=7,
                mec="white",
                mew=1,
                ecolor=INK,
                capsize=3,
                zorder=3,
            )
        unseen = [p for p in curve.points if not p.errors]
        ax.plot(
            [p.ebn0_db for p in unseen],
            [p.interval[1] for p in unseen],
            "v",
            mfc="white",
            mec=color,
            ms=8,
            zorder=3,
        )

    key = [
        Line2D([], [], color=MUTED, lw=2, label="Theory"),
        Line2D(
            [],
            [],
            color=MUTED,
            marker="o",
            ls="",
            ms=5,
            label="Simulated (95% intervals, often smaller than the marker)",
        ),
    ]
    if any(not p.errors for c in curves for p in c.points):
        key.append(
            Line2D(
                [], [], color=MUTED, marker="v", mfc="white", ls="", label="Upper bound (0 errors)"
            )
        )
    ax.legend(handles=key, loc="lower left", frameon=False, labelcolor=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=13)
    ax.set_xlabel("Eb/N0 (dB)", color=MUTED)
    ax.set_ylabel("Bit error rate", color=MUTED)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", color=GRID, labelcolor=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    return fig
