import numpy as np
import pytest

from sdrsim import signal


def test_db_hand_values():
    assert signal.to_db(1000.0) == pytest.approx(30.0)
    assert signal.to_db(0.5) == pytest.approx(-3.0102999566)
    assert signal.from_db(20.0) == pytest.approx(100.0)
    np.testing.assert_allclose(signal.from_db(np.array([0.0, 10.0])), [1.0, 10.0])


def test_power_counts_both_i_and_q():
    assert signal.power(np.array([3 + 4j, 0])) == pytest.approx(12.5)


def test_power_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        signal.power(np.array([]))


def test_snr_chain_hand_values():
    # QPSK, 2 bits per symbol: Es/N0 = Eb/N0 + 3.0103 dB.
    es = signal.ebn0_to_esn0_db(7.0, bits_per_symbol=2)
    assert es == pytest.approx(10.0102999566)
    # 4 samples per symbol spread the symbol energy: 6.0206 dB lower per sample.
    assert signal.esn0_to_snr_db(es, sps=4) == pytest.approx(3.9897000434)


def test_noise_variance_hand_value():
    assert signal.noise_variance(10.0) == pytest.approx(0.1)


def test_conversions_reject_nonpositive_counts():
    with pytest.raises(ValueError):
        signal.ebn0_to_esn0_db(0.0, bits_per_symbol=0)
    with pytest.raises(ValueError):
        signal.esn0_to_snr_db(0.0, sps=0)
