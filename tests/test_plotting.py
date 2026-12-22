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
