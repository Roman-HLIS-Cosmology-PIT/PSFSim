"""Tests for polychromatic PSF wavelength integration behavior."""

import numpy as np
import psfsim.polychrom
from scipy.signal import convolve2d


def _h(cycle):
    """
    Simple H-band test using the given cycle.

    Parameters
    ----------
    cycle : int
        The design cycle number.

    Returns
    -------
    None

    """

    # This will go out of the bandpass, and since req_in_band is True
    # by default the final wavelengths don't get used.
    p = psfsim.polychrom.PolychromaticPSF(6, 12.1, -2.2, np.linspace(1.4, 1.9, 6), frame="analysis")
    arr = p.compute_poly_psf(
        use_filter="H", ovsamp=8, postage_stamp_size=31, pupil_stamp_size=80, cycle=cycle, centerpix=False
    )

    # These are to alert us to things that change.
    # If you do a big enough model update, they might fail,
    # and you should assess whether the change is reasonable.
    assert 0.003 <= np.amax(arr) / np.sum(arr) <= 0.004

    # check that the diffraction spikes are there
    # draw a circle around the PSF and measure the Fourier modes in longitude
    N = 64
    sc = np.zeros(N)
    for i in range(N):
        x = 123.5 + 100.0 * np.cos(i * np.pi * 2.0 / N)
        y = 123.5 + 100.0 * np.sin(i * np.pi * 2.0 / N)
        xi = int(np.floor(x))
        yi = int(np.floor(y))
        xf = x - xi
        yf = y - yi
        sc[i] = arr[yi, xi] * (1 - xf) * (1 - yf) + arr[yi + 1, xi] * (1 - xf) * yf
        sc[i] += arr[yi, xi + 1] * xf * (1 - yf) + arr[yi + 1, xi + 1] * xf * yf
    sc /= np.mean(sc)
    scft = np.fft.ifft(sc)
    for i in range(N // 2 + 1):
        print(f"{scft[i].real:8.5f} {scft[i].imag:8.5f} {np.abs(scft[i]):8.5f}")

    # expect lots of m=6 and m=12, less of the others
    assert np.abs(scft[4]) < 0.06
    assert np.abs(scft[5]) < 0.06
    assert 0.09 < np.abs(scft[6]) < 0.2
    assert np.abs(scft[7]) < 0.06
    assert np.abs(scft[8]) < 0.06
    assert np.abs(scft[11]) < 0.06
    assert 0.09 < np.abs(scft[12]) < 0.2
    assert np.abs(scft[13]) < 0.08
    return arr


def test_diff():
    """Test the expected offset between the cycle 9 and cycle 10 polychromatic PSFs."""

    arr9 = _h(cycle=9)
    arr10 = _h(cycle=10)

    print(np.unravel_index(np.argmax(arr9), arr9.shape))
    print(np.unravel_index(np.argmax(arr10), arr10.shape))
    print(np.amax(arr10))

    err = np.amax(np.abs(arr9 - arr10))
    assert err < 0.15 * np.amax(arr10)

    # Cycle 261021 moves this PSF by about (-0.2, -0.6) native pixels relative to cycle 10
    # so the difference is dominated by the shift.
    d261021 = _h(cycle=261021) - arr10
    assert 1.5e-3 < np.amax(d261021) < 2.5e-3
    assert -2.5e-3 < np.amin(d261021) < -1.5e-3
    d261021[111:139, 111:139] = 0.0
    assert np.all(np.abs(d261021) < 1.0e-3)


def test_psf_2x2bin():
    """Test that 2x2 binning works."""

    obj_hires = psfsim.polychrom.PolychromaticPSF(
        4,
        20.15,
        5.12,
        wavelengths=[1.7],
        frame="analysis",
    )

    obj_lores = psfsim.polychrom.PolychromaticPSF(
        4,
        20.15,
        5.12,
        wavelengths=[1.7],
        frame="analysis",
    )

    psf_hires = obj_hires.compute_poly_psf(
        postage_stamp_size=25, ovsamp=12, use_filter="H", centerpix=False, cycle=10
    )
    psf_lores_crop = obj_lores.compute_poly_psf(
        postage_stamp_size=25, ovsamp=6, use_filter="H", centerpix=False, cycle=10
    )[1:-1, 1:-1]
    print(np.shape(psf_hires), np.shape(psf_lores_crop))

    _f = np.array([-0.125, 1.125, 1.125, -0.125])
    psf_bin = convolve2d(psf_hires, np.outer(_f, _f), mode="valid")[1::2, 1::2]
    print(np.shape(convolve2d(psf_hires, np.outer(_f, _f), mode="valid")), np.shape(psf_bin))

    assert np.all(np.abs(psf_lores_crop - psf_bin) < 1.5e-5)
    assert 0.0061 < np.amax(psf_lores_crop) < 0.0064
    # from astropy.io import fits
    # fits.PrimaryHDU(np.stack((psf_lores_crop, psf_bin, psf_lores_crop - psf_bin),
    #  axis=0)).writeto("a.fits", overwrite=True)
