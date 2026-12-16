"""Additional material data."""

import warnings

import numpy as np


def index_caf2(wl):
    """Index of refraction of CaF2.

    Based on fit to Project spreadsheet, RST-SYS-SPEC-0055, Revision E.

    Parameters
    ----------
    wl : float or np.array of float
        Wavelength in microns.

    Returns
    -------
    float or np.array of float
        Index of refraction.
    """

    if np.amin(wl) < 0.36 or np.amax(wl) > 2.51:
        warnings.warn("CaF2 fit out of range")

    x = -np.log(wl)
    return np.sqrt(
        2.0464625113
        + 0.0189327112 * x
        + 0.0066637132 * x**2
        + 0.0136220264 * x**3
        + 0.0006470024 * x**4
        + 0.0004090804 * x**5
    )


def index_stih1(wl):
    """Index of refraction of S-TiH1 titanate glass.

    Based on fit to Project spreadsheet, RST-SYS-SPEC-0055, Revision E.

    Parameters
    ----------
    wl : float or np.array of float
        Wavelength in microns.

    Returns
    -------
    float or np.array of float
        Index of refraction.
    """

    if np.amin(wl) < 0.36 or np.amax(wl) > 2.51:
        warnings.warn("S-TiH1 fit out of range")

    x = -np.log(wl)
    return np.sqrt(
        2.8713307325
        + 0.0937459077 * x
        + 0.0474474963 * x**2
        + 0.0703687040 * x**3
        + 0.0540020901 * x**4
        + 0.0488797388 * x**5
    )
