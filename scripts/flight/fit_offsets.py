"""
This script figures out the offsets from the ideal WFI geometry that should go into offsets.py,
based on the astrometric distortions.

It is separate and intended to be called once per model update --- don't run this as part of
your workflow, since it messes up offsets.py (although it puts it back, this won't be good
for some parallel workflows).

Call this with the SIAF file and cycle number as the command-line argument.

There needs to be a tmpdir/ directory where intermediate products can be stashed.

This runs through 16 iterations (way more than we need) and returns the parameters and residuals that
should be coded into offsets.py.

"""

import copy
import sys
from pathlib import Path

import numpy as np
import pysiaf
from psfsim import offsets
from psfsim.aberration_models import extract_basis_coefs
from psfsim.wfi_data import scapos

npar = 9  # can turn down the number of parameters here
steps = [1e-4, 1e-4, 1e-4, 0.1, 0.1, 0.05, 0.01, 0.01, 0.01, 0.01, 0.01][:npar]


FPOSLIST = [0.0]


def _residuals(p, cycle):
    """
    Gets residuals for a given parameters. Vector p has length npar.

    The returned residuals are in order of:
    d(delta x)/dxfpa, d(delta x)/dyfpa, (delta x),
    d(delta y)/dxfpa, d(delta y)/dyfpa, (delta y),
    d(delta focus)/dxfpa, d(delta focus)/dyfpa, (delta focus),

    Here ``cycle`` is the integer cycle number.

    """

    # checks
    assert len(p) == len(steps) == npar

    ost = offsets.offsets[cycle]

    # set biases
    stash = {
        "fbias_offset": copy.deepcopy(ost["fbias_offset"]),
        "sm_offset": copy.deepcopy(ost["sm_offset"]),
        "fpa_offset": copy.deepcopy(ost["fpa_offset"]),
    }
    ost["fbias_offset"]["VERTICAL"] = p[0]
    ost["fbias_offset"]["HORIZONTAL"] = p[1]
    ost["sm_offset"]["DZ"] = p[2]
    ost["fpa_offset"]["DX"] = p[3]
    ost["fpa_offset"]["DY"] = p[4]
    ost["fpa_offset"]["DZ"] = p[5]
    ost["fpa_offset"]["TILT"] = p[6]
    ost["fpa_offset"]["TIP"] = p[7]
    ost["fpa_offset"]["ROLL"] = p[8]
    if npar > 9:
        ost["sm_offset"]["DX"] = p[9]
        ost["sm_offset"]["DY"] = p[10]

    rc, dz, dpos = extract_basis_coefs(
        "tmpdir/zernikes.csv",
        "H",
        nn=64,
        return_coefs=True,
        verbose=False,
        fpos=FPOSLIST[0],
        return_delta_zernike=True,
        cycle=cycle,
    )

    # restore
    for tg in ["fbias_offset", "sm_offset", "fpa_offset"]:
        ost[tg] = stash[tg]

    # get distortion templates: dxt and dyt are arrays of possible x and y-offsets
    npos = np.shape(FPOSLIST[0])[0]  # number of field points being used

    resid = rc.T.flatten()

    # if constraining more than 9 parameters, add the corresponsing moments to the residual array
    if npar > 9:
        cdist = np.zeros(2)
        a = np.ones((npos, 4))
        a[:, 1:3] = FPOSLIST[0]
        a[:, 3] = FPOSLIST[0][:, 0] ** 2
        cdist[0] = np.linalg.lstsq(a, dpos[:, 0])[0][-1]
        a[:, 3] = FPOSLIST[0][:, 0] ** 2
        cdist[1] = np.linalg.lstsq(a, dpos[:, 1])[0][-1]
        resid = np.concatenate((resid, cdist))

    return resid, dz, dpos


def _setup(infile):
    """Convert SIAF to Zernike model."""

    nchip = 18
    ns = 5
    npt = nchip * ns**2
    fpos = np.zeros((npt, 2))
    xfpa = np.zeros((npt,))
    yfpa = np.zeros((npt,))

    rsiaf = pysiaf.Siaf("Roman", basepath=Path(infile).parent, filename=Path(infile).name)
    v2c, v3c = rsiaf["WFI_CEN"].idl_to_tel(0, 0)
    v2u, v3u = rsiaf["WFI_CEN"].idl_to_tel(0, 120)
    orient = np.arctan2(v3u - v3c, v2u - v2c)  # orientation of WFI +Y relative to V2/V3
    # print("# v2c, v3c, orient =", v2c, v3c, orient)
    with open("tmpdir/zernikes.csv", "w") as f:
        f.write("global_x,global_y,wavelength,Z1,Z2,Z3,Z4,Z5,Z6,Z7,Z8,Z9,Z10,Z11\n")
        for i in range(npt):
            sca = i // ns**2 + 1
            posy = (i % ns**2) // ns
            posx = ns - 1 - i % ns

            # These are in Python format where the lower-left is (0, 0), the "+1" to
            # PySIAF's Fortran format is in the rsiaf call.
            sci_x = posx * 4088 / (ns - 1) - 0.5
            sci_y = posy * 4088 / (ns - 1) - 0.5
            v2, v3 = rsiaf[f"WFI{sca:02d}_FULL"].sci_to_tel(sci_x + 1, sci_y + 1)  # arcsec

            dv2, dv3 = v2 - v2c, v3 - v3c
            fpos[i, 0] = (dv2 * np.sin(orient) - dv3 * np.cos(orient)) / 3600.0
            fpos[i, 1] = -(dv2 * np.cos(orient) + dv3 * np.sin(orient)) / 3600.0
            # print(f"{sca:2d} {sci_x:6.1f} {sci_y:6.1f} {fpos[i, 0]:7.4f} {fpos[i, 1]:7.4f}")
            xfpa[i] = scapos[sca - 1, 0] - 0.01 * (sci_x - 2043.5)
            yfpa[i] = scapos[sca - 1, 1] + 0.01 * (sci_y - 2043.5)
            f.write(f"{xfpa[i]},{yfpa[i]},1.58,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0\n")

    FPOSLIST[0] = fpos
    return ns, xfpa, yfpa


def _run_onestep(infile, cycle, p):
    """Run the optimizer."""

    ns, xfpa, yfpa = _setup(infile)

    r = _residuals(p, cycle)[0]

    # build matrix
    M = np.zeros((npar, npar))
    for i in range(npar):
        dp = np.zeros((npar,))
        dp[i] = steps[i] / 2.0
        M[:, i] = (_residuals(p + dp, cycle)[0] - _residuals(p - dp, cycle)[0]) / steps[i]
        print(":", i, M[:, i])

    U, S, Vh = np.linalg.svd(M)
    print("S=", S)
    print("left sing ev", U[:, -1])
    print("right sing ev", Vh[-1, :])

    for j in range(10):
        r, dz, dpos = _residuals(p, cycle)
        s = f"{j:2d}\n"
        for k in range(npar):
            s += f" {p[k]:16.9E}"
        s += "\n"
        # for k in range(npar):
        #     s += f" {r[k]:16.9E}"
        # s += "\n"
        for k in range(np.shape(dz)[-1]):
            s += f" {np.mean(dz**2, axis=0)[k]**0.5:16.9E}"
        s += "\n"
        print(s)
        change = -np.linalg.solve(M, r)
        p += change

        print(f"distortion error = {100*np.mean(dpos**2)**0.5:8.5f} pix rms/axis")

    # note SCA number = ichip + 1
    chip_offsets = np.zeros((18, 3))
    ost = offsets.offsets[cycle]
    if "chip_offsets" in ost:
        chip_offsets = np.zeros((18, 3)) if ost["chip_offsets"] is None else np.copy(ost["chip_offsets"])

    np.savetxt("tmpdir/astrom_err.dat", np.hstack((FPOSLIST[0], xfpa[:, None], yfpa[:, None], dpos)))
    np.savetxt("tmpdir/pars.dat", p)
    np.savetxt("tmpdir/chip_offsets.dat", chip_offsets)

    rmse = np.zeros(18)
    for ichip in range(18):
        _dpos = dpos[ichip * ns**2 : (ichip + 1) * ns**2, :]  # positional offset array
        _idv = np.ones((ns**2, 3))  # independent variables in fit

        for i in range(ns**2):
            posy = i // ns
            posx = ns - 1 - i % ns
            _idv[i, 1] = -40.88 * (posx / (ns - 1) - 0.5)  # FPA-aligned X is flipped from SCI X
            _idv[i, 2] = 40.88 * (posy / (ns - 1) - 0.5)  # positions in mm
        coef, resid, _, _ = np.linalg.lstsq(_idv, _dpos)
        mag = (coef[1, 0] + coef[2, 1]) / 2.0
        gam1 = (coef[1, 0] - coef[2, 1]) / 2.0
        gam2 = (-coef[1, 1] - coef[2, 0]) / 2.0
        rot = (-coef[1, 1] + coef[2, 0]) / 2.0
        print(f"{ichip+1:2d} {coef[0,0]:8.5f} {coef[0,1]:8.5f} {mag:8.5f} {gam1:8.5f} {gam2:8.5f} {rot:8.5f}")

        rmse[ichip] = np.sqrt(np.sum(resid) / ns**2)

        chip_offsets[ichip, 0] -= coef[0, 0]
        chip_offsets[ichip, 1] -= coef[0, 1]
        chip_offsets[ichip, 2] -= (coef[1, 1] - coef[2, 0]) / 2.0 * 180.0 / np.pi

    for ichip in range(18):
        print(
            f"{ichip+1:2d} {chip_offsets[ichip,0]:12.5E} {chip_offsets[ichip,1]:12.5E} "
            f"{chip_offsets[ichip,2]:12.5E}   {rmse[ichip]:10.4E}"
        )

    return p, chip_offsets


def _run(infile, cycle, nstep):
    """Run the optimizer many times."""

    ost = offsets.offsets[cycle]
    p = np.zeros(npar)
    for k in range(nstep):
        print(f"iteration {k} of {nstep}:\n-----")
        p, co = _run_onestep(infile, cycle, p)
        ost["chip_offsets"] = co
        print("")


_run(sys.argv[1], int(sys.argv[2]), 16)
