"""Figures. The only module that imports matplotlib."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib.axes import Axes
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
    """One configuration: simulated points and, if known, theory as a function of Eb/N0 in dB."""

    label: str
    points: Sequence[BerPoint]
    theory: Callable[[np.ndarray], np.ndarray] | None = None


def _style(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=13)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", color=GRID, labelcolor=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)


def _draw_points(
    ax: Axes, x: Sequence[float], points: Sequence[BerPoint], color: str, marker: str
) -> None:
    """Measured BERs with 95% intervals; points without errors as triangles at the upper bound."""
    seen = [(v, p) for v, p in zip(x, points, strict=True) if p.errors]
    unseen = [(v, p) for v, p in zip(x, points, strict=True) if not p.errors]
    if seen:
        rate = np.array([p.ber for _, p in seen])
        low, high = np.array([p.interval for _, p in seen]).T
        ax.errorbar(
            [v for v, _ in seen], rate, yerr=[rate - low, high - rate], fmt=marker, color=color,
            ms=4, mec="white", mew=0, ecolor=INK, capsize=0, zorder=3,
        )  # fmt: skip
    if unseen:
        ax.plot(
            [v for v, _ in unseen], [p.interval[1] for _, p in unseen], "v",
            mfc="white", mec=color, ms=8, zorder=3,
        )  # fmt: skip


def _upper_bound_key(curves: Sequence["BerCurve | ParameterCurve"]) -> list[Line2D]:
    if all(p.errors for c in curves for p in c.points):
        return []
    style = dict(color=MUTED, marker="v", mfc="white", ls="")
    return [Line2D([], [], **style, label="Upper bound (0 errors)")]


def ber_figure(curves: Sequence[BerCurve], title: str) -> Figure:
    """BER against Eb/N0: theory as lines, simulation as markers with 95% intervals.

    Curves are named at their ends, or in the legend if any has no theory line to name.
    A point with no errors is drawn as a downward triangle at its upper bound, never as zero.
    """
    if not 1 <= len(curves) <= len(SERIES):
        raise ValueError(f"can plot 1 to {len(SERIES)} curves, got {len(curves)}")
    fig = Figure(figsize=(7.5, 5.2), layout="constrained", facecolor="white")
    ax = fig.add_subplot()
    ax.set_yscale("log")
    name_at_end = all(c.theory for c in curves)
    for curve, color, marker in zip(curves, SERIES, MARKERS, strict=False):
        if curve.theory:
            db = [p.ebn0_db for p in curve.points]
            x = np.linspace(min(db), max(db), 200)
            y = curve.theory(x)
            ax.plot(x, y, color=color, lw=2, zorder=2)
            if name_at_end:
                ax.annotate(
                    curve.label, (x[-1], y[-1]), (10, 0), textcoords="offset points",
                    va="center", color=INK,
                )  # fmt: skip
        _draw_points(ax, [p.ebn0_db for p in curve.points], curve.points, color, marker)

    key = [Line2D([], [], color=MUTED if name_at_end else SERIES[0], lw=2, label="Theory")]
    if name_at_end:
        key.append(
            Line2D([], [], color=MUTED, marker="o", ls="", ms=4, label="Simulated, 95% interval")
        )
    else:
        key += [
            Line2D([], [], color=c, marker=m, ls="", ms=4, label=f"{curve.label}, 95% interval")
            for curve, c, m in zip(curves, SERIES, MARKERS, strict=False)
        ]
    key += _upper_bound_key(curves)
    ax.legend(handles=key, loc="lower left", frameon=False, labelcolor=INK)
    _style(ax, title, "Eb/N0 (dB)", "Bit error rate")
    return fig


@dataclass(frozen=True)
class SnrCurve:
    """Measured output SNR against input SNR, both in dB. theory is None if no formula exists."""

    label: str
    input_db: np.ndarray
    output_db: np.ndarray
    theory: Callable[[np.ndarray], np.ndarray] | None = None


def snr_figure(curves: Sequence[SnrCurve], title: str, xlabel: str) -> Figure:
    """Output SNR against input SNR: theory as solid lines, simulation as markers.

    Without a theory, thin dashes join the markers to guide the eye.
    """
    if not 1 <= len(curves) <= len(SERIES):
        raise ValueError(f"can plot 1 to {len(SERIES)} curves, got {len(curves)}")
    fig = Figure(figsize=(7.5, 5.2), layout="constrained", facecolor="white")
    ax = fig.add_subplot()
    key = []
    for curve, color, marker in zip(curves, SERIES, MARKERS, strict=False):
        if curve.theory:
            x = np.linspace(min(curve.input_db), max(curve.input_db), 200)
            line = dict(color=color, lw=2, ls="-")
            ax.plot(x, curve.theory(x), **line, zorder=2)
        else:
            line = dict(color=color, lw=1, ls="--")
            ax.plot(curve.input_db, curve.output_db, **line, zorder=2)
        ax.plot(curve.input_db, curve.output_db, marker, color=color, ms=6, mec="white", zorder=3)
        key.append(Line2D([], [], **line, marker=marker, ms=6, mec="white", label=curve.label))
    ax.legend(handles=key, loc="upper left", frameon=False, labelcolor=INK)
    _style(ax, title, xlabel, "Output SNR (dB)")
    return fig


def recovery_figure(
    t_ms: np.ndarray, message: np.ndarray, panels: Sequence[tuple[str, np.ndarray]], title: str
) -> Figure:
    """One panel per (name, recovered signal), each over the transmitted message."""
    fig = Figure(figsize=(7.5, 2.4 * len(panels) + 0.6), layout="constrained", facecolor="white")
    axes = fig.subplots(len(panels), 1, sharex=True, sharey=True, squeeze=False)[:, 0]
    for ax, (name, recovered) in zip(axes, panels, strict=True):
        ax.plot(t_ms, message, color="#b8b8b8", lw=5, label="Message")
        ax.plot(t_ms, recovered, color=SERIES[0], lw=2, label="Recovered")
        _style(ax, name, "", "Amplitude")
        ax.title.set_fontsize(11)
    axes[-1].set_xlabel("Time (ms)")
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13)
    return fig


def constellation_figure(panels: Sequence[tuple[str, np.ndarray]], title: str) -> Figure:
    """Scatter plots of complex samples side by side, one per (name, samples)."""
    fig = Figure(figsize=(3.1 * len(panels), 4.3), layout="constrained", facecolor="white")
    axes = fig.subplots(1, len(panels), sharex=True, sharey=True, squeeze=False)[0]
    for ax, (name, z) in zip(axes, panels, strict=True):
        ax.plot(z.real, z.imag, ".", color=SERIES[0], ms=4, alpha=0.35, mec="none")
        _style(ax, name, "I", "")
        ax.title.set_fontsize(11)
        ax.set(xlim=(-1.8, 1.8), ylim=(-1.8, 1.8), aspect="equal")
    axes[0].set_ylabel("Q")
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13)
    return fig


def eye_figure(x: np.ndarray, sps: int, first: int, traces: int, title: str) -> Figure:
    """Overlay two-symbol slices of a real waveform; `first` is the sample index of a symbol."""
    fig = Figure(figsize=(7.5, 4.2), layout="constrained", facecolor="white")
    ax = fig.add_subplot()
    t = np.arange(-sps, sps + 1) / sps
    slices = np.array([x[first + n * sps - sps : first + n * sps + sps + 1] for n in range(traces)])
    ax.plot(t, slices.T, color=SERIES[0], lw=1, alpha=0.12)
    _style(ax, title, "Time from the symbol instant (symbols)", "I")
    return fig


def traces_figure(
    x: np.ndarray, panels: Sequence[tuple[str, str, np.ndarray]], xlabel: str, title: str
) -> Figure:
    """Stacked line plots sharing x, one per (name, y label, values)."""
    fig = Figure(figsize=(7.5, 2.4 * len(panels) + 0.6), layout="constrained", facecolor="white")
    axes = fig.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
    for ax, (name, ylabel, y) in zip(axes, panels, strict=True):
        ax.plot(x, y, color=SERIES[0], lw=1.5)
        _style(ax, name, "", ylabel)
        ax.title.set_fontsize(11)
    axes[-1].set_xlabel(xlabel)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13)
    return fig


@dataclass(frozen=True)
class ParameterCurve:
    """BER against some setting other than Eb/N0, with theory sampled at theory_x.

    With a single curve, the label names its theory line.
    """

    label: str
    x: Sequence[float]
    points: Sequence[BerPoint]
    theory_x: np.ndarray
    theory_y: np.ndarray


def ber_parameter_figure(
    curves: Sequence[ParameterCurve],
    title: str,
    xlabel: str,
    log_x: bool = False,
    reference: tuple[str, float] | None = None,
) -> Figure:
    """BER against a design parameter. reference is a named level, drawn as a dashed line."""
    if not 1 <= len(curves) <= len(SERIES):
        raise ValueError(f"can plot 1 to {len(SERIES)} curves, got {len(curves)}")
    fig = Figure(figsize=(7.5, 5.2), layout="constrained", facecolor="white")
    ax = fig.add_subplot()
    ax.set_yscale("log")
    if log_x:
        ax.set_xscale("log")
    key = []
    for curve, color, marker in zip(curves, SERIES, MARKERS, strict=False):
        ax.plot(curve.theory_x, curve.theory_y, color=color, lw=2, zorder=2)
        _draw_points(ax, curve.x, curve.points, color, marker)
        style = dict(color=color, marker=marker, ms=4, mew=0)
        key.append(Line2D([], [], lw=2, **style, label=curve.label))
    if len(curves) == 1:
        key = [
            Line2D([], [], color=SERIES[0], lw=2, label=curves[0].label),
            Line2D([], [], **style, ls="", label="Simulated, 95% interval"),
        ]
    key += _upper_bound_key(curves)
    ax.legend(handles=key, loc="best", frameon=False, labelcolor=INK)
    if reference:
        name, level = reference
        ax.axhline(level, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
        ax.annotate(
            f"{name}: {level:.2e}", (1, level), (0, -12), xycoords=("axes fraction", "data"),
            textcoords="offset points", ha="right", color=MUTED,
        )  # fmt: skip
    _style(ax, title, xlabel, "Bit error rate")
    return fig
