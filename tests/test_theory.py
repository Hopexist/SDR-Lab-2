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


def test_am_output_snr_hand_values():
    assert theory.snr_dsb_sc(30.0) == pytest.approx(30.0)
    assert theory.snr_dsb_sc(30.0, np.radians(60)) == pytest.approx(30 - 6.0206, abs=1e-4)
    # mu = 1 with a tone: a third of the power is message, so the penalty is 4.771 dB.
    assert theory.snr_dsb_lc(30.0, 1.0, 0.5) == pytest.approx(30 - 4.7712, abs=1e-4)
    assert theory.snr_dsb_lc(30.0, 0.8, 0.5) == pytest.approx(23.8458, abs=1e-3)


def test_fm_hand_values():
    # 3 * 25 / 2 = 37.5, or 15.74 dB, for a tone at beta = 5.
    assert theory.snr_fm(30.0, 5.0, 0.5) == pytest.approx(45.7403, abs=1e-4)
    # The usual textbook figure for 75 us and 15 kHz is about 13 dB.
    assert theory.deemphasis_gain_db(15e3) == pytest.approx(13.2, abs=0.05)


def test_fm_click_model_joins_the_simple_formula_at_high_cnr():
    for beta in (1.0, 5.0):
        gamma_db = 20 + 10 * np.log10(2 * (beta + 1))
        simple = theory.snr_fm(gamma_db, beta, 0.5)
        assert theory.snr_fm_clicks(20.0, beta) == pytest.approx(simple, abs=1e-3)
        assert theory.snr_fm_clicks(5.0, beta) < simple - 15 - 5


def test_fm_click_model_keeps_the_input_shape():
    assert np.shape(theory.snr_fm_clicks(10.0, 5.0)) == ()
    assert np.shape(theory.snr_fm_clicks(np.arange(4.0), 5.0)) == (4,)


def test_required_ebn0_inverts_the_ber_formula():
    for db in (0.0, 6.79, 10.0):
        assert theory.ebn0_db_qpsk(float(theory.ber_qpsk_awgn(db))) == pytest.approx(db)
