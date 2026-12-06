"""Script to describe the cycle 261021 Zernikes (up to Z210) in terms of surface basis functions,
with the filter surface (S1) left out of the H fit.

Same as ``convert_z210.py``, except for the first (H) filter: only M1, M3 and the FPA are fitted and
the S1 coefficients stay at 0. One filter's table cannot separate the filter surface from the
common surfaces (e.g. a constant focus can come from M1, the FPA or S1), so S1 is defined as zero
in H. The other filters fit only S1, as in ``convert_z210.py``, so their S1 coefficients describe
each filter relative to H.

Requires the directories:

- ``indata/`` : should have the cycle 261021 .csv files for WFI Imaging Mode.

- ``outdata/`` : where we write ``perturbations_h_no_s1.csv``.

Note the output is in *nanometers* (multiply by 1e-6 to get mm), and this has to be re-run
if you change the basis set. The header also records the basis set.

"""

from pathlib import Path

import numpy as np
import pysiaf
from psfsim.aberration_models import extract_basis_coefs
from psfsim.basis import basis_set_cy261021 as basis_set

# remind us of where things start
for obj in basis_set.basis:
    b = basis_set.basis[obj]
    print(obj, b.start, b.N, b)

# filters
wfi_filters = {"H": "158", "R": "062", "Z": "087", "Y": "106", "J": "129", "F": "184", "K": "213", "W": "146"}
flts = list(wfi_filters.keys())
nfilters = len(flts)
nmodes = basis_set.N

data = np.zeros((nmodes, nfilters))

# load the SIAF file
infile = "roman_siaf_inflight_20261021.xml"
rsiaf = pysiaf.Siaf("Roman", basepath=Path(infile).parent, filename=Path(infile).name)

nmin = None
nmax = basis_set.basis["S1"].start  # H: S1 is the last block, so this fits everything except S1
p = None
c = 3
for i in range(nfilters):
    filter = flts[i]

    print(f"\n---\nFILTER {filter}{wfi_filters[filter]}\n")
    p = extract_basis_coefs(
        f"indata/WIM_F{wfi_filters[filter]:s}_zernikes_cycle261021.csv",
        filter,
        nn=128,
        pars_input=p,
        nmin=nmin,
        nmax=nmax,
        smin=0.05,
        c=c,
        basis=basis_set,
        fpos=np.zeros((450, 2)),  # 25 points per SCA; replaced by the SIAF field angles
        cycle=261021,
        siaf=rsiaf,
    )
    print(p)
    data[:, i] = p

    # other filters: only S1
    nmin = basis_set.basis["S1"].start
    nmax = None
    c = 3

# save to a file, in *nanometers*
header = ",".join(flts) + "\nbasis: basis_set_cy261021; S1 fixed at 0 in H (other filters' S1 relative to H)"
np.savetxt("outdata/perturbations_h_no_s1.csv", 1.0e6 * data, delimiter=",", fmt="%.4f", header=header)
