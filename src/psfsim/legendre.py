import numpy as np
from .polychrom import PolychromaticPSF
from scipy.special import legendre
from astropy.io import fits
from numpy.polynomial import legendre as legendre_poly


def psfsim_to_legendre(
    sca,
    stamp_size=128,
    oversamp=6,
    legendre_order=2,
    write_coeffs=False,
    coeffs_file=None,
):
    """Convert a PSF from psfsim to a Legendre polynomial expansion.

    Parameters
    ----------
    psf_file : str
        The path to the PSF file. -> ND: We probably don't need this anymore, might want to replace with zernikes or something...
    sca: int
        The sca number at which to draw the PSF (range: 1 to 18, inclusive).
    stamp_size: int, optional
        The size of the PSF stamp. Default is 128.
    oversamp: int, optional
        The oversampling factor for the PSF stamp. Default is 6.
    legendre_order : int, optional
        Polynomial order for Legendre polynomial expansion. Default is 5.
    normbox : int, optional
        If given, normalizes the PSF to integrate to 1 in the specified box size (which may be
        different from the region size used in Piff; we envision it will be larger if the PSF has
        far wings that are not re-fit by Piff, e.g., from a physical model or fit to scattered
        light in stacked bright stars, etc.).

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
    # ND: This first bit is just finding where to evaluate the true function to at various different points. It returns u,v and a set of weights.

    quad_points, quad_weights = legendre_poly.leggauss(legendre_order + 1)
    # transform quad_points from [-1,1] to [0, 4088]
    # ND: We now transform from [-1,1] to pixel coordinates
    quad_coords = 2044.0 * quad_points + 2043.5
    # Precompute 1D Legendre basis functions at the quadrature points.
    # ND: This computes the values of the functions at these points and then creates coefficients based on these values
    basis_functions = np.array(
        [legendre_poly.legval(quad_points, [0] * k + [1]) for k in range(legendre_order + 1)]
    )
    # Initialize coefficient array.
    coeffs = np.zeros(
        ((legendre_order + 1) ** 2, stamp_size * oversamp, stamp_size * oversamp), dtype=np.float32
    )
    # Now, we draw the PSF at the given points.
    # ND: At the specified points, we want to draw the true PSF now using PSFSim instead of Piff.
    for iu, x in enumerate(quad_coords):
        for iv, y in enumerate(quad_coords):
            # KD: Won't need to do this since we're not reading in from piff
            # get sub-PSFs in each region
            wavelengths = np.linspace(1.4, 1.8, 5)  # H - band
            psf = PolychromaticPSF(sca, x, y, wavelengths)
            stamp = psf.compute_poly_psf(
                postage_stamp_size=stamp_size,
                optical_psf_only=False,
                pupil_stamp_size=stamp_size,
                ovsamp=oversamp,
                use_filter="H",
                cycle=10,
                reflect=False,
            )
            # ND: this needs to be replaced with the PSFSim functions that I sent above. Also, I think we can simplify this a little bit for our use case without needing to loop through the oversamp, but worth checking with Chris.

            # KD: can also ignore this, PSFSim has normalization we can call in
            # normalization
            # ND: this needs to be replaced with the PSFSim functions that I sent above.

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
