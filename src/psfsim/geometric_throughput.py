"""Functions to make geometric throughput maps."""


import numpy as np

from psfsim.romantrace import _RomanRayBundle

from .wfi_coordinate_transformations import from_fpa_to_angle, from_sca_to_fpa


def geomarea_from_field_point(xan, yan, raybundle_sidelength, cycle, filter):
    """Gets the geometric area at a field point.

    Parameters
    ----------
    xan, yan : float
        Field position in degrees.
    raybundle_sidelength : int
        The grid size for ray tracing; must be even.
    cycle : int
        The optical design/model cycle used.
    filter : str
        The filter as a 1-character code.

    Returns
    -------
    float
        The geometrical area (excluding obstructions) in square millimeters.

    """

    width = 2500

    rb = _RomanRayBundle(
        float(xan),
        float(yan),
        int(raybundle_sidelength),
        filter,
        width=width,
        idealgeom=False,
        ghostpath=False,
        savexy=True,
        cycle=cycle,
        save_bundle_history=False,
    )
    open_mask = np.asarray(rb.open, dtype=bool).reshape(-1)
    xy = np.asarray(rb.xyFPA, dtype=float).reshape(-1, 2)
    if len(xy) != len(open_mask):
        raise ValueError(f"Ray mask/FPA length mismatch: {len(open_mask)} vs {len(xy)}")
    good = open_mask & np.all(np.isfinite(xy), axis=1)
    n_total = open_mask.size
    n_open = int(np.count_nonzero(good))
    throughput = n_open / n_total if n_total else np.nan
    return throughput * width**2


def costheta_r2_s2(sca, sci_x, sci_y):
    """Get the inverse-square distance from the S2 location, with cos theta factors.

    This is mainy used to get the Lambertian approximation for the diffuser illumination pattern.

    Parameters
    ----------
    sca : int
        The chip number (1-18).
    sci_x, sci_y : float
        The science coordinate position, with active pixel corners at (0, 0) and (4087, 4087).

    Returns
    -------
    float
        The inverse square distance in meters from the filter S2 location to the FPA location,
        multiplied by cos(theta) cos(theta') where theta is the angle from the base ray (accounts
        for the geometrical foreshortening).

    """

    x_fpa, y_fpa = from_sca_to_fpa(sca, 0.01 * (sci_x - 2043.5), -0.01 * (sci_y - 2043.5))
    from_s2_to_fpa = np.array([x_fpa, -154.347291 + y_fpa, 655.770638])
    r = np.sqrt(np.sum(from_s2_to_fpa**2))
    costhetaprime = from_s2_to_fpa[2] / r
    tilt = 0.23116  # tilt of base ray in radians
    from_s2_to_fpa[1:] = (
        np.array([[np.cos(tilt), np.sin(tilt)], [-np.sin(tilt), np.cos(tilt)]]) @ from_s2_to_fpa[1:]
    )

    costheta = from_s2_to_fpa[2] / r
    r *= 0.001  # convert to meters
    return costheta * costhetaprime / r**2


def geomarea_from_chip(sca, sci_x, sci_y, raybundle_sidelength, cycle, filter, norm=False):
    """Gets the geometric area at an image position.

    Parameters
    ----------
    sca : int
        The chip number (1-18).
    sci_x, sci_y : float
        The science coordinate position, with active pixel corners at (0, 0) and (4087, 4087).
    raybundle_sidelength : int
        The grid size for ray tracing; must be even.
    cycle : int
        The optical design/model cycle used.
    filter : str
        The filter as a 1-character code.
    norm : bool, optional
        Whether to normalize by a Lambertian spot at filter S2.

    Returns
    -------
    float
        If `norm` is False (default), the geometrical area (excluding obstructions) in square millimeters.

        If `norm` is True, then divides by what you would get with a perfect diffuser at S2.

    """

    wlref = {
        "R": 0.62,
        "Z": 0.87,
        "Y": 1.06,
        "J": 1.29,
        "H": 1.58,
        "F": 1.84,
        "K": 2.13,
        "W": 1.46,
    }  # in microns

    x_fpa, y_fpa = from_sca_to_fpa(sca, 0.01 * (sci_x - 2043.5), -0.01 * (sci_y - 2043.5))
    xan, yan = from_fpa_to_angle(
        (x_fpa, y_fpa),
        wavelength=wlref[filter],
        ray_trace=True,
        use_filter=filter,
        cycle=cycle,
        force_sca=sca,
    )
    out = geomarea_from_field_point(xan, yan, raybundle_sidelength, cycle, filter)

    if norm:
        out /= costheta_r2_s2(sca, sci_x, sci_y) * 0.67369**2

    return out
