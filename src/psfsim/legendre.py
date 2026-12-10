import numpy as np
from astropy.io import fits
from numpy.polynomial import legendre as legendre_poly

from .polychrom import PolychromaticPSF


def psfsim_to_legendre(
    sca,
    stamp_size=128,
    oversamp=6,
    legendre_order=2,
    use_filter="H",
    cycle=261021,
    extra_aberrations=None,
    write_coeffs=False,
    coeffs_file=None,
):
    """Convert a PSF from psfsim to a Legendre polynomial expansion.

    Parameters
    ----------
    sca: int
        The sca number at which to draw the PSF (range: 1 to 18, inclusive).
    stamp_size: int, optional
        The size of the PSF stamp. Default is 128.
    oversamp: int, optional
        The oversampling factor for the PSF stamp. Default is 6.
    legendre_order : int, optional
        Polynomial order for Legendre polynomial expansion. Default is 5.
    use_filter : str, optional
        The filter as a string (e.g., "H").
    cycle : int, optional
        The cycle number to draw from.
    extra_aberrations: float array, optional
        Parameters corresponding to zernike polynomials for introducing aberrations that
        add to the optical path length and produce different aberrations. Supports up to
        5 parameters (Z2, Z3, Z4, Z5, and Z6 in that order). The effects of each polynomial
        are as follows:
        Z2: horizontal centering
        Z3: vertical centering
        Z4: focus
        Z5: astigmatism
        Z6: also astigmatism
    write_coeffs : bool, optional
        Whether to write the coefficients to a file. Default is False.
    coeffs_file : str, optional
        The path to the FITS file where the coefficients will be saved. Required if write_coeffs is True.
        Will overwrite the file if it already exists.

    Returns
    -------
    coeffs : np.ndarray of shape ((legendre order + 1)**2, stamp_size*oversamp, stamp_size*oversamp)
        The coefficients of the Legendre polynomial expansion.
    """

    if write_coeffs and not (coeffs_file is not None and coeffs_file.lower().endswith(".fits")):
        raise ValueError(
            "If you'd like to write the coefficients to a file, please provide a valid file path."
        )

    # Now, find the points at which you want to draw the PSF
    # which is given by the Gauss Legendre method. This should capture
    # the spatial variance in the PSF through the Legendre polynomials.

    quad_points, quad_weights = legendre_poly.leggauss(legendre_order + 1)
    # transform quad_points from [-1,1] to [0, 4088]
    quad_coords = 2044.0 * quad_points + 2043.5
    # Precompute 1D Legendre basis functions at the quadrature points.
    basis_functions = np.array(
        [legendre_poly.legval(quad_points, [0] * k + [1]) for k in range(legendre_order + 1)]
    )
    # Initialize coefficient array.
    coeffs = np.zeros(
        ((legendre_order + 1) ** 2, stamp_size * oversamp, stamp_size * oversamp), dtype=np.float32
    )

    # get the wavelength range
    wls = {
        "R": (0.48, 0.76),
        "Z": (0.76, 0.977),
        "Y": (0.927, 1.192),
        "J": (1.131, 1.454),
        "H": (1.380, 1.774),
        "F": (1.683, 2.0),
        "K": (1.95, 2.3),
        "W": (0.927, 2.0),
    }
    (wlmin, wlmax) = wls[use_filter]

    # Now, we draw the PSF at the given points.
    for iu, x in enumerate(quad_coords):
        for iv, y in enumerate(quad_coords):
            # get sub-PSFs in each region
            wavelengths = np.linspace(wlmin, wlmax, 5)
            psf = PolychromaticPSF(sca, x, y, wavelengths)
            stamp = psf.compute_poly_psf(
                postage_stamp_size=stamp_size,
                optical_psf_only=False,
                pupil_stamp_size=stamp_size,
                ovsamp=oversamp,
                use_filter=use_filter,
                cycle=cycle,
                reflect=False,
            )

            # For each pair of Legendre orders, update the corresponding coefficient image
            idx = 0
            for v_order in range(legendre_order + 1):
                for u_order in range(legendre_order + 1):
                    # Legendre polynomial normalization. Also includes oversamp**2 because
                    # IMCOM expects the PSF to sum to 1 (so think of this as "fraction of response
                    # in each subpixel").
                    norm = (2 * u_order + 1) * (2 * v_order + 1) / 4.0 / oversamp**2
                    weight = (
                        norm
                        * quad_weights[iu]
                        * quad_weights[iv]
                        * basis_functions[u_order, iu]
                        * basis_functions[v_order, iv]
                    )
                    coeffs[idx, :, :] += weight * stamp
                    idx += 1
    if write_coeffs:
        fits.PrimaryHDU(coeffs).writeto(coeffs_file, overwrite=True)
    return coeffs
