import numpy as np

from rockclass.features.power_spectrum import power_spectrum


def test_power_law_slope():
    """The estimator must recover the slope of a field with a known power spectrum."""
    N, n = 256, 2.0
    rng = np.random.default_rng(0)
    k1 = np.fft.fftfreq(N)
    kx, ky = np.meshgrid(k1, k1, indexing="ij")
    k = np.hypot(kx, ky)
    k[0, 0] = np.inf                                   # zero out the mean mode
    field = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * k ** (-n / 2)).real
    kc, Pk = power_spectrum(field, n_bins=20)
    mid = (kc > 0.02) & (kc < 0.2)
    slope = np.polyfit(np.log(kc[mid]), np.log(Pk[mid]), 1)[0]
    assert abs(slope + n) < 0.3


def test_pk_shapes_and_positivity():
    rng = np.random.default_rng(1)
    kc, Pk = power_spectrum(rng.standard_normal((128, 128)), n_bins=16)
    assert kc.shape == Pk.shape == (16,)
    assert np.all(Pk > 0) and np.all(np.diff(kc) > 0)