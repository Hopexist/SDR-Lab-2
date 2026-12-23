import io

import numpy as np
import pytest

from sdrsim import plotting, theory
from sdrsim.ber import BerPoint


def curve(*points):
    return plotting.BerCurve("label", points, theory.ber_qpsk_awgn)


def test_zero_errors_are_drawn_as_an_upper_bound():
    empty = BerPoint(10.0, 0, 1000)
    fig = plotting.ber_figure([curve(BerPoint(0.0, 80, 1000), empty)], "t")
    triangles = [ln for ln in fig.axes[0].lines if ln.get_marker() == "v"]
    assert list(triangles[0].get_ydata()) == [empty.interval[1]]
    fig.savefig(io.BytesIO())


def test_rejects_too_many_curves():
    with pytest.raises(ValueError):
        plotting.ber_figure([curve(BerPoint(0.0, 1, 10))] * 4, "t")


def test_snr_curve_without_theory_draws_only_the_measurement():
    x = np.array([0.0, 10.0])
    fig = plotting.snr_figure([plotting.SnrCurve("envelope", x, x - 1)], "t", "x")
    for line in fig.axes[0].lines:
        np.testing.assert_array_equal(line.get_ydata(), x - 1)
    fig.savefig(io.BytesIO())


def test_recovery_figure_has_one_panel_per_signal():
    t = np.arange(5.0)
    assert len(plotting.recovery_figure(t, t, [("a", t), ("b", t)], "t").axes) == 2


def test_ber_figure_names_curves_in_the_legend_when_one_has_no_theory():
    bare = plotting.BerCurve("receiver", [BerPoint(0.0, 90, 1000)])
    fig = plotting.ber_figure([curve(BerPoint(0.0, 80, 1000)), bare], "t")
    names = [text.get_text() for text in fig.axes[0].get_legend().get_texts()]
    assert names == ["Theory", "label, 95% interval", "receiver, 95% interval"]


def test_receiver_figures_draw():
    z = np.exp(1j * np.arange(100.0))
    plotting.constellation_figure([("a", z), ("b", z)], "t").savefig(io.BytesIO())
    plotting.traces_figure(z.real, [("a", "y", z.imag)], "x", "t").savefig(io.BytesIO())
    eye = plotting.eye_figure(z.real, sps=4, first=8, traces=5, title="t")
    assert len(eye.axes[0].lines) == 5


def test_parameter_figure_draws_reference_and_theory():
    x = np.array([1.0, 2.0])
    points = [BerPoint(8.0, 50, 1000), BerPoint(8.0, 40, 1000)]
    one = plotting.ParameterCurve("a", x, points, x, np.array([0.05, 0.04]))
    fig = plotting.ber_parameter_figure([one], "t", "bits", reference=("limit", 0.03))
    assert any(np.all(np.asarray(line.get_ydata()) == 0.03) for line in fig.axes[0].lines)
    fig.savefig(io.BytesIO())


def test_parameter_figure_draws_zero_errors_as_an_upper_bound():
    empty = BerPoint(8.0, 0, 1000)
    x = np.array([1.0, 2.0])
    one = plotting.ParameterCurve("a", x, [BerPoint(8.0, 50, 1000), empty], x, 0.05 / x)
    axes = plotting.ber_parameter_figure([one], "t", "bits").axes[0]
    triangles = [ln for ln in axes.lines if ln.get_marker() == "v"]
    assert list(triangles[0].get_xdata()) == [2.0]
    assert list(triangles[0].get_ydata()) == [empty.interval[1]]
    assert "Upper bound (0 errors)" in [t.get_text() for t in axes.get_legend().get_texts()]
