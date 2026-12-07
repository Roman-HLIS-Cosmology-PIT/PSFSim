"""Optics objects."""

import warnings
from importlib.resources import files

import numpy as np
import pandas as pd
from astropy.io import fits

from . import wfi_data, zernike
from .basis import basis_set_cy10, basis_set_cy261021
from .perturbations import cycle10_perturbations, cycle261021_perturbations
from .romantrace import RomanRayBundle, fratio_scale
from .wfi_coordinate_transformations import from_fpa_to_angle, from_sca_to_fpa


def altgriddata(points, values, xi):
    """
    Quadratic fitting function.

    This is a substitute for ``scipy.interpolate.griddata`` when we have 5 points
    and want to fit a quadratic, minus the x^2-y^2 term.

    Paramters
    ---------
    points : np.ndarray of float
        The coordinates of the 5 points where we have values; shape (5, 2).
    values : np.ndarray of flat
        The values to interpolate; shape (5,).
    xi : (float, float)
        The location to interpolate to.

    Returns
    -------
    float
        The interpolated value.

    """

    # Set up the linear system.
    # Order of coefficients is 1, x, y, x*y, x^2+y^2.
    bval = np.zeros((5, 5))  # bval[i,j] is the ith basis function at jth point

    bval[0, :] = 1.0
    bval[1, :] = points[:, 0]
    bval[2, :] = points[:, 1]
    bval[3, :] = points[:, 0] * points[:, 1]
    bval[4, :] = points[:, 0] ** 2 + points[:, 1] ** 2

    mat = bval @ bval.T
    vec = bval @ values

    coefs = np.linalg.solve(mat, vec)

    return (
        coefs[0]
        + coefs[1] * xi[0]
        + coefs[2] * xi[1]
        + coefs[3] * xi[0] * xi[1]
        + coefs[4] * (xi[0] ** 2 + xi[1] ** 2)
    )


def fit_linfunc(f):
    """
    Helper function to do a linear fit: f = a + b*x + c*y.

    Excludes nans. Here x and y start at 0.

    Parameters
    ----------
    f : np.ndarray of float
        The function to fit. Should be a 2D array, ``f[y, x]``.

    Returns
    -------
    coefs : np.ndarray of float
        The coefficients of the fit. Length 4: a, b, c, rmserr.

    """

    # get the x and y coordinates.
    x, y = np.meshgrid(
        np.arange(np.shape(f)[1]).astype(np.float64), np.arange(np.shape(f)[0]).astype(np.float64)
    )
    x = np.where(np.isfinite(f), x, np.nan)
    y = np.where(np.isfinite(f), y, np.nan)
    f = np.where(np.isfinite(f), f, np.nan)

    # set up linear system
    mat = np.zeros((3, 3))
    vec = np.zeros(3)
    mat[0, 0] = np.count_nonzero(np.isfinite(f))
    mat[0, 1] = mat[1, 0] = np.nansum(x)
    mat[0, 2] = mat[2, 0] = np.nansum(y)
    mat[1, 1] = np.nansum(x**2)
    mat[2, 2] = np.nansum(y**2)
    mat[1, 2] = mat[2, 1] = np.nansum(x * y)
    vec[0] = np.nansum(f)
    vec[1] = np.nansum(x * f)
    vec[2] = np.nansum(y * f)

    # fill solution
    coefs = np.zeros(4)
    coefs[:3] = np.linalg.solve(mat, vec)
    err = f - coefs[0] - coefs[1] * x - coefs[2] * y
    coefs[-1] = np.sqrt(np.nansum(err**2) / mat[0, 0])

    return coefs


def compute_jacobian(u, dx=1.0, dy=1.0):
    """
    Computes the Jacobian for entrance --> exit pupil.

    Parameters
    ----------
    u : np.ndarray of float
        3D array of exit pupil positions; ``u[iy, ix, ic]`` is the orthographic
        direction of the outgoing ray in entrance pixel (ix, iy). The components are
        ic == 0 for the x-component of `u` and ic == 1 for the y-component of `u`.
    dx, dy : float, optional
        The entrance pupil grid spacings.

    Returns
    -------
    np.ndarray of float
        The Jacobian, d(u_x,u_y)_out / d(x,y)_in. Shape is (`N`, `N`, 2, 2), where the
        first 2 axes refer to the shape of `u`, and the second 2 axes are matrix axes.

    """

    # Compute gradients for each component
    dux_dx, dux_dy = np.gradient(u[..., 0], dx, dy, axis=(1, 0))
    duy_dx, duy_dy = np.gradient(u[..., 1], dx, dy, axis=(1, 0))

    # Construct the Jacobian
    jacobian = np.empty((u.shape[0], u.shape[1], 2, 2))
    jacobian[..., 0, 0] = dux_dx  # d(u_x)/dx
    jacobian[..., 0, 1] = dux_dy  # d(u_x)/dy
    jacobian[..., 1, 0] = duy_dx  # d(u_y)/dx
    jacobian[..., 1, 1] = duy_dy  # d(u_y)/dy

    return jacobian


def u_from_xyi(rb, thres=0.5):
    """
    Performs a linear regression of u vs xyi for a bundle object.
    To be used as distortion matrix for raytrace objects with a ghost path.
    Returns a coefficient array as a dictionary.

    Arguments
    ---------
    rb: raytrace object
        The bundle to perform fitting on.
    thres: int, optional
        Open ray threshold. Default is 0.5. Must be between 0-1.
    Returns
    --------
    coeff: dict
        Coefficient array as a dictionary, where:
            coeff["Slope"] is a (2, 2) matrix.
            coeff["Intercept"] is a (2,) vector.

    """
    open_rays = np.where(rb.open > thres)
    xyi = rb.xyi[:, :, :][open_rays]
    u = rb.u[:, :, :][open_rays]
    xyi_stacked = np.hstack([xyi, np.ones([u.shape[0], 1], u.dtype)])
    M = np.linalg.lstsq(xyi_stacked, u, rcond=None)[0]
    A = M[0:2, :]
    b = M[2, :]
    coeff = {}
    coeff["Slope:"] = A
    coeff["Intercept:"] = b
    return coeff


class GeometricOptics:
    """
    Geometric optics object.

    Parameters
    ----------
    scanum : int
        The SCA number.
    scax, scay : float
        The pixel positions on the SCA (in mm, FPA coordinates relative to the SCA center).
    wavelength : float, optional
        The vacuum wavelength in microns.
    use_filter : str
        The filter as a 1-character string.
    ulen : int, optional
        The size of array for pupil sampling.
    ray_trace : bool, optional
        Whether to use ray tracing.
    pixelsampling : float, optional
        Desired FFT-based output pixel sampling in microns.
    cycle : int, optional
        Which cycle to use for the Zernike modes.
    mjd : float, optional
        The MJD to use for the optical model.
    ghost : bool, optional
        Whether to include the ghost path from refraction in the optical filter.
        Default: False. Only can be true if ray_trace=True.
    idealmirror : bool, optional
        Whether to use an ideal mirror in the optical model. Default: False.
    perturbations : dict, optional
        If provided, replaces the default perturbations in the cycle model. Should contain the keys:

        - ``arr``: np.ndarray

        - ``basis``: psfsim.basis.RomanBasisSet

          The number of basis modes, ``basis.N``, must equal the number of entries in ``arr``.

    Attributes
    ----------
    wavelength : float
        The vacuum wavelength in microns.
    scanum : int
        The SCA number.
    scax, scay : float
        The pixel positions on the SCA (in mm, FPA coordinates relative to the SCA center).
    xan, yan : float
        The field angles in degrees.
    use_filter : str
        The filter as a 1-character string.
    ulen : int
        The FFT length (and pupil grid size).
    ucen, vcen : float
        The orthographic coordinates at the exit pupil of the center of the pupil image.
    du : float
        The grid spacing in orthographic coordinates at the exit pupil.
    path_difference : np.ndarray of float
        The wavefront map in microns. Shape (`ulen`, `ulen`).
    rb : psfsim.romantrace.RayBundle
        The ray trace object.
    a_lanczos : int, optional
        The order of Lanczos kernel apodization to use for the high-resolution pupil.
    ghost : bool
        Whether to include the ghost path from refraction in the optical filter.
        Default: False. Only can be true if ray_trace=True.
    idealmirror : bool
        Whether to use an ideal mirror in the optical model. Default: False.

    Methods
    -------
    __init__
        Constructor.
    u_array
        Gets the 2D array of u.
    v_array
        Gets the 2D array of v.
    compute_distortion_matrix
        Computes the distortion matrix.
    compute_determinant
        Determinant of distortion matrix.
    load_pupil_mask
        Loads the pupil mask.
    path_diff
        Path difference map.

    """

    def __init__(
        self,
        scanum,
        scax,
        scay,
        wavelength=0.48,
        use_filter="H",
        ulen=2048,
        ray_trace=True,
        pixelsampling=1.00,
        a_lanczos=3,
        cycle=261021,
        mjd=None,
        ghost=False,
        idealmirror=False,
        perturbations=None,
    ):
        # sca position in mm
        # wavelength in micrometers

        self.wavelength = wavelength
        self.dsX = pixelsampling  # pixel spacing in microns
        self.pupilLength = 18751.5  # in mm
        self.samplingwidth = (self.wavelength / self.dsX) * self.pupilLength  # in mm for raytrace
        self.ghost = ghost
        self.idealmirror = idealmirror

        self.scanum = scanum
        self.scax = scax
        self.scay = scay
        # print(self.scaX, self.scaY)

        self.xout, self.yout = from_sca_to_fpa(self.scanum, self.scax, self.scay)
        self.posOut = np.array([self.xout, self.yout])

        # Set up u,v array for computations of Zernicke Polynomials
        self.ulen = ulen

        self.a_lanczos = a_lanczos

        # Go with some version of centered sampling if not using ray trace
        if not ray_trace:
            self.umin = (-0.5) * wavelength / self.dsX
            self.umax = (0.5) * wavelength / self.dsX
            self.uX = np.linspace(self.umin, self.umax, self.ulen)
            self.uY = np.linspace(self.umin, self.umax, self.ulen)
            self.uArray, self.vArray = np.meshgrid(self.uX, self.uY)
            if self.ghost:
                raise ValueError("ghost must be False if raytrace is False.")

        self.pupilSampling = self.ulen

        # Get angular coordinates
        self.xan, self.yan = from_fpa_to_angle(
            self.posOut,
            wavelength=self.wavelength,
            ray_trace=ray_trace,
            use_filter=use_filter,
            cycle=cycle,
            force_sca=scanum,
        )

        self.use_filter = use_filter

        # load perturbation data
        self.cycle = cycle
        self.mjd = mjd
        self.perturbations = None
        if cycle == 10:
            self.perturbations = {"arr": cycle10_perturbations(use_filter), "basis": basis_set_cy10}
        if cycle == 261021:
            self.perturbations = {"arr": cycle261021_perturbations(use_filter), "basis": basis_set_cy261021}
        if perturbations is not None:
            self.perturbations = perturbations
        if (cycle < 10) and (self.ghost):
            raise ValueError("ghost must be False for cycle < 10")

        # Compute Distortion Matrix and dterminant
        self.distortionMatrix = self.compute_distortion_matrix(method="raytrace")
        self.determinant = self.compute_determinant()

        # Obtain pupil Mask
        self.pupil_mask = self.load_pupil_mask(use_ray_trace=ray_trace)
        u = np.where(self.pupil_mask > 0, self.pupil_mask_u[:, :, 0], np.nan)
        v = np.where(self.pupil_mask > 0, self.pupil_mask_u[:, :, 1], np.nan)
        self.uvcoefs = [fit_linfunc(u), fit_linfunc(v)]
        self.ucen = self.uvcoefs[0][0] + (self.uvcoefs[0][1] + self.uvcoefs[0][2]) * (self.ulen - 1.0) / 2.0
        self.vcen = self.uvcoefs[1][0] + (self.uvcoefs[1][1] + self.uvcoefs[1][2]) * (self.ulen - 1.0) / 2.0
        self.du = (self.uvcoefs[0][1] + self.uvcoefs[1][2]) / 2.0

        self.urhoPolar = np.sqrt((self.u_array() - self.ucen) ** 2 + (self.v_array() - self.vcen) ** 2)
        self.uthetaPolar = np.arctan2(self.v_array() - self.vcen, self.u_array() - self.ucen)

        # Load pupil mask from raytrace - more accurate
        # self.uArray = self.pupilMaskU[:, :, 0]
        # self.vArray = self.pupilMaskU[:, :, 1]
        # self.umin = np.min(self.uArray)
        # self.umax = np.max(self.uArray)
        # self.vmin = np.min(self.vArray)
        # self.vmax = np.max(self.vArray)
        # self.ucen = 0.5 * (self.umin + self.umax)
        # self.vcen = 0.5 * (self.vmin + self.vmax)
        # Get path difference map
        self.path_difference = self.path_diff(use_ray_trace=ray_trace)

        # self.integrand = self.pupilMask*self.determinant\
        # *expm(2*np.pi/self.wavelength*1j*self.pathDifference)
        # self.x_minus = (-1)**np.array(range(ulen))#used to translate ftt to image center
        # self.ph = np.outer(self.x_minus, self.x_minus) #phase required to translate fft to center
        # self.eArray = np.fft.fft2(self.integrand*self.ph)
        # self.magEArray = abs(self.eArray)

    def u_array(self):
        """
        Gets the 2D array of u.
        """

        x, y = np.meshgrid(np.linspace(0, self.ulen - 1, self.ulen), np.linspace(0, self.ulen - 1, self.ulen))
        coefs = self.uvcoefs[0]
        return coefs[0] + coefs[1] * x + coefs[2] * y

    def v_array(self):
        """
        Gets the 2D array of v.
        """

        x, y = np.meshgrid(np.linspace(0, self.ulen - 1, self.ulen), np.linspace(0, self.ulen - 1, self.ulen))
        coefs = self.uvcoefs[1]
        return coefs[0] + coefs[1] * x + coefs[2] * y

    def compute_distortion_matrix(self, method="raytrace"):
        """
        Computes the distortion matrix.

        Parameters
        ----------
        method : str, optional
            If "poly", uses the pre-computed polynomial fit.
            The default (recommended) is "raytrace".

        Returns
        -------
        np.ndarray of float
            The 2x2 Jacobian matrix, d(xan,yan)/d(fpax,fpay); units of mm^-1.

        """

        if method == "poly":
            # Load in polynomial fits to Jacobian
            wavindex = np.argmin(wfi_data.wavelength - self.wavelength)
            coeff = wfi_data.angle_to_fpa_poly_coefficients[wavindex]
            xpowers = wfi_data.exponents[:, 0]
            ypowers = wfi_data.exponents[:, 1]
            newpowersx = np.clip(xpowers - 1, 0, None)
            newpowersy = np.clip(ypowers - 1, 0, None)

            self.newpolyorder = np.empty((2, 2, 2, 21), dtype=object)
            self.newpolyorder[0][0] = np.stack((newpowersx, ypowers), axis=1)
            self.newpolyorder[0][1] = np.stack((xpowers, newpowersy), axis=1)
            self.newpolyorder[1][0] = np.stack((newpowersx, ypowers), axis=1)
            self.newpolyorder[1][1] = np.stack((xpowers, newpowersy), axis=1)
            self.newpolyorder = np.moveaxis(self.newpolyorder, 3, 2)

            jacob = np.empty((2, 2, 21), dtype=object)
            jacob[0][0] = xpowers * coeff[:, 0]
            jacob[0][1] = ypowers * coeff[:, 0]
            jacob[1][0] = xpowers * coeff[:, 1]
            jacob[1][1] = ypowers * coeff[:, 1]

            mat = np.sum(jacob * np.prod(np.power(self.posOut, self.newpolyorder), axis=3), axis=2)
            mat *= np.pi / 180
        elif method == "raytrace":
            raytrace = RomanRayBundle(
                self.xan,
                self.yan,
                7,
                self.use_filter,
                wl=self.wavelength * 0.001,
                hasE=True,
                ghostpath=self.ghost,
                idealmirror=self.idealmirror,
                a_lanczos=self.a_lanczos,
                cycle=self.cycle,
                force_sca=self.scanum,
            )
            if self.ghost:
                fit = u_from_xyi(raytrace)
                mat = fit["Slope:"]
            else:
                mat = compute_jacobian(
                    raytrace.u,
                    dx=raytrace.xyi[0, 1, 0] - raytrace.xyi[0, 0, 0],
                    dy=raytrace.xyi[0, 1, 0] - raytrace.xyi[0, 0, 0],
                )[3, 3, :, :]
                # mat has units of inverse mm
        else:
            raise Exception("Invalid method for computing distortion matrix")
        return mat

    def compute_determinant(self):
        """
        Determinant of distortion matrix.

        Returns
        -------
        float
            The determinant of the FPA --> field angle mapping, in mm^-2.

        """

        determinant = (
            self.distortionMatrix[0][0] * self.distortionMatrix[1][1]
            - self.distortionMatrix[1][0] * self.distortionMatrix[0][1]
        )
        return determinant

    def load_pupil_mask(self, use_ray_trace=True):
        """
        Loads the pupil mask.

        Also sets the pupil coordinates.

        Parameters
        ----------
        use_ray_trace : bool, optional
            Ray traced pupil mask (Only turn off for testing, if stpsf-data is
            available.)

        Returns
        -------
        np.ndarray of float
            The pupil mask. This is a 2D array, with the axes aligned with the
            entrance pupil (see ``docs/coordinates.rst``).

        """

        jacobian = np.linalg.inv(-self.pupilLength * self.distortionMatrix)

        if use_ray_trace:
            # First pass traces with a bounding pupil size to
            # determine actual pupil extent. Low res ray trace.
            rb_initial = RomanRayBundle(
                self.xan,
                self.yan,
                128,  # lower res to speed up initial pass
                self.use_filter,
                width=3000.0,
                wl=self.wavelength * 0.001,
                hasE=True,
                jacobian=jacobian,
                a_lanczos=self.a_lanczos,
                errs=self.perturbations,
                ghostpath=self.ghost,
                idealmirror=self.idealmirror,
                cycle=self.cycle,
                force_sca=self.scanum,
            )

            # Find bounding box of open pupil
            open_indices = np.where(rb_initial.open)
            if len(open_indices[0]) > 0:
                y_min, y_max = open_indices[0].min(), open_indices[0].max()
                x_min, x_max = open_indices[1].min(), open_indices[1].max()
                # Add a small margin
                margin = 10
                y_min = max(0, y_min - margin)
                y_max = min(127, y_max + margin)
                x_min = max(0, x_min - margin)
                x_max = min(127, x_max + margin)

                # Calculate bounding width in mm
                pupil_width_pixels = max(x_max - x_min, y_max - y_min)
                bounded_width = 3000.0 * pupil_width_pixels / 128.0
                # print(f"Bounding pupil width determined from initial ray trace: {bounded_width:.2f} mm")
            else:
                bounded_width = self.samplingwidth

            # Scale pupilSampling proportionally to maintain same physical resolution.
            # After integer rounding, adjust width so width/pixels exactly matches the
            # original samplingwidth/pupilSampling ratio.
            width_ratio = bounded_width / self.samplingwidth
            scaled_pupilSampling = max(1, int(np.round(self.pupilSampling * width_ratio)))
            target_parity = self.ulen % 2
            if scaled_pupilSampling % 2 != target_parity:
                scaled_pupilSampling += 1
            bounded_width = self.samplingwidth * scaled_pupilSampling / self.pupilSampling

            # Second pass: trace at full resolution with bounded width
            self.rb = RomanRayBundle(
                self.xan,
                self.yan,
                scaled_pupilSampling,
                self.use_filter,
                width=bounded_width,
                wl=self.wavelength * 0.001,
                hasE=True,
                jacobian=jacobian,
                errs=self.perturbations,
                ghostpath=self.ghost,
                idealmirror=self.idealmirror,
                cycle=self.cycle,
                force_sca=self.scanum,
            )

            self.rb = self.rb.pad(self.ulen)
            mask = self.rb.open
            self.pupil_mask_u = self.rb.u
            self.pupil_mask_s = self.rb.s
            self.pupil_mask_xin = self.rb.xyi

        else:
            dirName = "./stpsf-data/WFI/pupils/"
            pupilMaskString = f"SCA{self.scanum}_full_mask.fits.gz"
            file = fits.open(dirName + pupilMaskString)
            mask = file[0].data

        return mask

    def path_diff(self, use_ray_trace=True):
        """
        Path difference map. The behavior depends on the selected cycle.


        The method is:

        - in Cycle 9, looks up the Zernike modes
        - in Cycle 10 and above, uses the perturbation model

        Returns
        -------
        np.ndarray of float
            The path difference map; same shape as ``self.u_array()``.
            Units of microns. This map is in the convention that a longer path is positive.

        """

        # Cycle 10
        if self.cycle >= 10:
            # I don't expect people will use this, but it prevents an error.
            if not use_ray_trace:
                warnings.warn("using Cycle 10 without ray trace!")
                return np.zeros(np.shape(self.u_array))

            path_diff = self.rb.s - np.sum(self.rb.s * self.rb.open) / np.sum(self.rb.open)
            return path_diff * 1000.0  # convert to microns

        # Below here, we must be in Cycle 9
        if self.cycle != 9:
            raise ValueError("Cycle {self.cycle:d} not defined.")

        infile = files("psfsim.data").joinpath("wim_zernikes_cycle9.csv.gz")  # reads data directory
        mydata = pd.read_csv(infile, sep=",", header=0, compression="gzip")
        # Define mask to desired wavelength and correct X and Y (Need to modify to within bounds):
        snap_wl_0 = np.array(mydata["wavelength"]).flatten()
        snap_wl = snap_wl_0[np.argmin(np.abs(snap_wl_0 - self.wavelength))]
        mask1 = (np.abs(mydata["wavelength"] - snap_wl) < 0.001) & (mydata["sca"] == self.scanum)
        # print(np.where(mask1 == True))
        localx = mydata["local_x"][mask1]
        localy = mydata["local_y"][mask1]
        # The aberrations in "wim_zernikes_cycle9.csv.gz" are given at positions local_x and local_y,
        # which are in FPA coordinate frame (relative to the SCA center).
        # Since self.scax, self.scay are in analysis frame, we must rotate the local_x and local_y
        # by 180 degrees (equivalent to a minus sign in each) to land in the correct place.
        points = np.stack((-localx, -localy)).T
        # print(points)
        path_diff = 0
        for i in range(22):
            zIndex = i + 1
            zString = f"Z{zIndex}"
            zernCoeffsToInterpolate = np.asarray(mydata[zString][mask1])
            zernCoeff = altgriddata(points, zernCoeffsToInterpolate, (self.scax, self.scay))
            nZern, mZern = zernike.noll_to_zernike(i + 1)

            # the (u, v) system is flipped from the Project spreadsheet on the X-axis
            # because there is the inversion (x_in, y_in) -> (u, v)
            # and the y-flip of the pupil image
            f = (-1) ** (mZern + (zIndex if mZern != 0 else 0))
            zernCoeff *= f

            path_diff -= (
                zernCoeff
                * self.wavelength
                * zernike.zernike(nZern, mZern, 2 * fratio_scale * self.urhoPolar, self.uthetaPolar)
            )
            # - sign since OPD in the file has a sign difference
            # need the conversion to microns --- thanks Claude!
        return path_diff
