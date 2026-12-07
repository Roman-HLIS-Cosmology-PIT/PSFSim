"""Script to write the cycle 261021 aberration tables from STPSF in the layout read by
<<<<<<< HEAD
``convert_cy261021.py``.
=======
``convert_cy261021.py``.git p
>>>>>>> 4db04da (Pulled previous change)

The cycle 261021 Zernike tables can be found in the STPSF data files (version 2.3.0),
after downloading look at the folder ``stpsf-data/WFI/aberrations/``, there are files
``{filter}_25fields_zernike_Z210_multiwavelength.csv``, with one file per filter.
``extract_basis_coefs`` reads tables in the layout of the Project's earlier tables (e.g.
``WIM_F158_zernikes_cycle10.csv``). This script only relabels and rescales:

- 1-based science pixels (``SCI_X``, ``SCI_Y``) -> ``local_x``, ``local_y`` in mm from the SCA
  center, FPA axes.
- ``global_x``, ``global_y`` = SCA center (``psfsim.wfi_data.scapos``) + local.
- Zernikes are converted from meters -> waves and wavelength from nm -> microns.
- Only keep one wavelength per file (the effective wavelength), as this is the
  only one ``extract_basis_coefs`` uses.
 uses.
 - The tables' own field-angle columns are not used: the fit takes the field angles from the SIAF.

Requires the directories:

- ``stpsf/`` : the STPSF tables above (e.g. a link to ``$STPSF_PATH/WFI/aberrations``).

- ``indata/`` : where to write output files of the form: ``WIM_{filter}_zernikes_cycle261021.csv`` etc.

To fit fewer Zernikes, set ``jmax`` to a smaller value, the default is to use all 210.

"""

import numpy as np
from psfsim.wfi_data import scapos

# filters
wfi_filters = {"H": "158", "R": "062", "Z": "087", "Y": "106", "J": "129", "F": "184", "K": "213", "W": "146"}

jmax = 210  # last Noll Zernike written

for filter in wfi_filters:
    infile = f"stpsf/F{wfi_filters[filter]:s}_25fields_zernike_Z210_multiwavelength.csv"
    outfile = f"indata/WIM_F{wfi_filters[filter]:s}_zernikes_cycle261021.csv"

    # read the table (the header may start with a byte-order mark)
    with open(infile, "r", encoding="utf-8-sig") as f:
        header = [name.strip() for name in f.readline().split(",")]
    data = np.loadtxt(infile, delimiter=",", skiprows=1, encoding="utf-8-sig", ndmin=2)

    # keep the middle wavelength
    waves = np.unique(data[:, header.index("wave")])  # nm
    wave = waves[len(waves) // 2]
    rows = data[data[:, header.index("wave")] == wave]
    wavelength = wave * 1.0e-3  # microns

    # positions: 1-based science pixels -> mm from the SCA center (FPA axes), and FPA position
    sca = rows[:, header.index("SCA#")].astype(int)
    local_x = -0.01 * (rows[:, header.index("SCI_X")] - 2044.5)
    local_y = 0.01 * (rows[:, header.index("SCI_Y")] - 2044.5)
    global_x = scapos[sca - 1, 0] + local_x
    global_y = scapos[sca - 1, 1] + local_y

    # Zernikes: meters -> waves
    zernikes = rows[:, [header.index(f"Z{j:d}") for j in range(1, jmax + 1)]] / (wavelength * 1.0e-6)

    out = np.column_stack(
        [
            sca,
            np.full(len(sca), wavelength),
            rows[:, header.index("Fov#")],
            local_x,
            local_y,
            global_x,
            global_y,
            zernikes,
        ]
    )
    names = ["sca", "wavelength", "field_point", "local_x", "local_y", "global_x", "global_y"]
    names += [f"Z{j:d}" for j in range(1, jmax + 1)]
    fmt = ["%d", "%.6f", "%d"] + ["%.8f"] * 4 + ["%.10e"] * jmax
    np.savetxt(outfile, out, delimiter=",", header=",".join(names), comments="", fmt=fmt)

    print(
        f"FILTER {filter}{wfi_filters[filter]}: {len(sca)} points, {wavelength:.4f} micron, "
        f"Z1-Z{jmax} -> {outfile}"
    )
