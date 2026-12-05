"""Utility functions for handling SCAs, etc."""

import numpy as np

from ..wfi_data import scapos


def get_closest_sca_from_fpa(fpapos):
    """Gets the SCA that is closest to that point on the focal plane.

    Parameters
    ----------
    fpapos: np.array of float
        A length-2 array (x and y position in mm).

    Returns
    -------
    int
        The closest SCA number in the range 1..18.

    """

    dist = np.array(fpapos)[None, :] - scapos
    err = np.amax(np.abs(dist), axis=1) + 1.0e-8 * np.hypot(dist[:, 0], dist[:, 1])
    # the hypot term is a tie-breaker
    return 1 + np.argmin(err)
