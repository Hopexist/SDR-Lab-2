import numpy as np
import pytest
from scipy.stats import norm

from sdrsim import theory


def test_q_function_matches_scipy():
    x = np.linspace(-6, 8, 57)
    np.testing.assert_allclose(theory.q_function(x), norm.sf(x), rtol=1e-12)
    assert theory.q_function(0.0) == pytest.approx(0.5)


def test_qpsk_awgn_reference_values():
    # Textbook points: BER 1e-5 needs Eb/N0 of about 9.59 dB, and 0 dB gives 7.865e-2.
    assert theory.ber_qpsk_awgn(9.588) == pytest.approx(1e-5, rel=0.01)
    assert theory.ber_qpsk_awgn(0.0) == pytest.approx(7.865e-2, rel=1e-3)


def test_phase_error_limits():
    db = np.arange(0.0, 11.0)
    np.testing.assert_allclose(theory.ber_qpsk_phase_error(db, 0.0), theory.ber_qpsk_awgn(db))
    # At 45 degrees half the bits sit on the decision boundary: the BER never drops below 1/4.
    assert theory.ber_qpsk_phase_error(30.0, np.pi / 4) == pytest.approx(0.25)
    np.testing.assert_allclose(
        theory.ber_qpsk_phase_error(db, 0.2), theory.ber_qpsk_phase_error(db, -0.2)
    )
