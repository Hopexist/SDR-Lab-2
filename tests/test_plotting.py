import io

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
