"""
This has utility functions for the optical perturbations.

It will be updated with additional cycles as needed.

"""

from importlib.resources import files

import numpy as np


def _load_cycle(cy):
    """Makes a dictionary with the data from that cycle."""

    # the data itself
    infile = files("psfsim.data").joinpath(f"cycle{cy:d}_perturbations.csv")  # reads data directory
    perturbations = np.loadtxt(infile, delimiter=",", comments="#") * 1.0e-6  # convert from nm to mm

    # now read the header to get the order of the filters
    with open(infile, "r") as f:
        header = f.readline()
    col = {}
    j = 0
    for c in header:
        if c.isalpha():
            col[c] = j
            j += 1

    # legacy scaling from Cycle 10 file
    if cy == 10:
        perturbations[-25:, :] *= 8.0 * 7.935**2

    return {
        "columns": col,  # dictionary mapping filter letters to columns
        "data": perturbations,  # in mm
    }


# load the data
cycle10data = _load_cycle(10)
cycle261021data = _load_cycle(261021)


def cycle10_perturbations(use_filter):
    """
    Gets the perturbation vector for the designated filter.

    Parameters
    ----------
    use_filter : str
        The filter name (starts with unique letter: Y, J, etc.)

    Returns
    -------
    np.ndarray
        The perturbations (in mm) for that filter.

    """

    return cycle10data["data"][:, cycle10data["columns"][use_filter[0]]]


def cycle261021_perturbations(use_filter):
    """
    Gets the perturbation vector for the designated filter.

    Parameters
    ----------
    use_filter : str
        The filter name (starts with unique letter: Y, J, etc.)

    Returns
    -------
    np.ndarray
        The perturbations (in mm) for that filter.

    """

    return cycle261021data["data"][:, cycle261021data["columns"][use_filter[0]]]
