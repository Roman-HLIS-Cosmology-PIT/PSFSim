Roman WFI Geometric Throughput
==============================

Overview
--------

``roman_throughput.py`` is a standalone command-line utility for calculating
geometric throughput and effective geometric entrance-pupil area across the
18 sensor chip assemblies (SCAs) of the Nancy Grace Roman Space Telescope
Wide Field Instrument (WFI), using PSFSim ray tracing.

The script constructs detector-native superpixel targets, solves for the field
angles (XAN, YAN) that land at those targets, and measures the fraction of open
rays in each final ray bundle. Results are saved as CSV files for subsequent
analysis, visualization, and detector-to-detector comparison. A companion YAML
file allows users to change the scientific and execution settings without
editing the Python source.

The output contains one row per sampled superpixel center, not one row per
ray or optical surface interaction. This is a geometric throughput calculation,
not a full wavelength-dependent photometric throughput model.

Default geometry and sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 52 48

   * - Quantity
     - Default
   * - Filter
     - J
   * - Number of SCAs
     - 18
   * - Detector dimensions
     - 4096 x 4096 pixels
   * - Pixel pitch
     - 10 micrometers (0.010 mm)
   * - Detector width
     - 40.96 mm
   * - Superpixel dimensions
     - 128 x 128 pixels (1.28 x 1.28 mm)
   * - Sampling grid per SCA
     - 32 x 32
   * - Total field locations
     - 18,432
   * - Entrance-pupil sampling square width
     - 2500 mm
   * - Solver bundle sidelength
     - 8 (64 nominal rays)
   * - Final bundle sidelength
     - 30 (900 nominal rays)
   * - Landing-error tolerance
     - 0.10 mm

The full default run uses 16,588,800 nominal final-measurement rays, excluding
seed calibration and iterative solver traces. The calculation is serial.

Installation
------------

Requirements
~~~~~~~~~~~~

* Python 3.10 or newer (subject to compatibility with your PSFSim checkout).
* NumPy, pandas, SciPy, and PyYAML.
* A working PSFSim installation exposing ``psfsim.romantrace._RomanRayBundle``.

Place the script and its companion configuration together, for example:

.. code-block:: text

   PSFSim/
   |-- psfsim/
   |-- scripts/
   |   |-- roman_throughput.py
   |   |-- roman_throughput.yaml
   |   `-- README.rst
   `-- ...

Activate the Python environment containing PSFSim (``myenv`` is an example):

.. code-block:: bash

   conda activate myenv
   conda install numpy pandas scipy pyyaml

Alternatively, install the required general-purpose Python packages using pip
in the active environment:

.. code-block:: bash

   python -m pip install numpy pandas scipy pyyaml

If PSFSim is not already installed, follow the installation instructions for
its repository. Confirm that the expected ray-tracing API is available:

.. code-block:: bash

   python -c "from psfsim.romantrace import _RomanRayBundle"

Run the following examples from the directory containing the script, or supply
its full path. The ``--help`` and ``--dry-run`` options require the general
Python dependencies but do not require PSFSim itself.

Quick start
-----------

Inspect the available command-line options:

.. code-block:: bash

   python roman_throughput.py --help

Check the default target grid without tracing rays or writing output files:

.. code-block:: bash

   python roman_throughput.py --dry-run

Expected default diagnostics include::

   Filter: J | ideal geometry: False | ghostpath: False
   Detector width: 40.96 mm | tile width: 1.28 mm
   Grid: 32x32 sampled tiles/SCA | step: 1
   Requested locations: 18,432
   Nominal final rays/location: 900
   Dry run: no ray tracing or output writes

Run the full default calculation:

.. code-block:: bash

   python roman_throughput.py

The script automatically loads ``roman_throughput.yaml`` located next to the
Python script. If that file is absent, built-in defaults are used. To select a
different YAML file, use:

.. code-block:: bash

   python roman_throughput.py --config my_config.yaml

Recommended first test
~~~~~~~~~~~~~~~~~~~~~~

Before running the entire focal plane, trace ten locations on SCA 18 using a
coarser sampling step:

.. code-block:: bash

   python roman_throughput.py --scas 18 --superpixel-step 4 --max-locations 10

The full sampled grid for these settings contains 64 locations. To continue
from the ten completed locations to all 64, use the same SCA and sampling
settings without the development limit (assuming ``MAX_LOCATIONS: null`` in
the YAML):

.. code-block:: bash

   python roman_throughput.py --scas 18 --superpixel-step 4 --resume

Inspect the CSV results and landing errors before starting a full calculation.
For a full run, preferably use a new configuration with separate output and
checkpoint paths. To deliberately replace the test outputs with the default
full grid, if the YAML retains the default sampling and selection settings:

.. code-block:: bash

   python roman_throughput.py --overwrite

.. warning::

   ``--overwrite`` permits a fresh run to replace existing files. Preserve any
   test results you want to retain before using this option.

Configuration
-------------

The supplied ``roman_throughput.yaml`` contains the following defaults.
Unspecified keys retain their built-in defaults. Command-line overrides take
precedence over the YAML for supported options. Unknown keys are rejected.
YAML ``null``, ``true``, and ``false`` correspond to Python ``None``, ``True``,
and ``False``.

.. code-block:: yaml

   # Optical configuration
   FILTER: "J"
   IDEAL_GEOM: false
   THROUGHPUT_GHOSTPATH: false
   THROUGHPUT_RAYBUNDLE_WIDTH_MM: 2500.0

   # Detector geometry and sampling
   THROUGHPUT_PIXEL_SIZE_MM: 0.010
   THROUGHPUT_DETECTOR_NPIX: 4096
   THROUGHPUT_SUPERPIXEL_NPIX: 128
   SELECTED_SCAS: null
   SUPERPIXEL_STEP: 1

   # Entrance-pupil sampling
   THROUGHPUT_RAYBUNDLE_SIDELENGTH: 30
   SOLVER_RAYBUNDLE_SIDELENGTH: 8

   # Inverse seed calibration and solver bounds (degrees)
   SEED_XAN_MIN: -0.45
   SEED_XAN_MAX: 0.45
   SEED_YAN_MIN: -0.45
   SEED_YAN_MAX: 0.45
   SEED_GRID_N: 9

   # Least-squares solver
   FIELD_SOLVER_XTOL: 1.0e-7
   FIELD_SOLVER_FTOL: 1.0e-7
   FIELD_SOLVER_GTOL: 1.0e-7
   FIELD_SOLVER_MAX_NFEV: 20
   MAX_ACCEPTABLE_LANDING_ERROR_MM: 0.10

   # Execution and checkpointing
   MAX_LOCATIONS: null
   CHECKPOINT_EVERY: 100
   PROGRESS_EVERY: 1
   RESUME_FROM_CHECKPOINT: false
   RETRY_FAILED: false
   OVERWRITE: false

   # Output files
   THROUGHPUT_CHECKPOINT_PATH: "roman_wfi_geometric_throughput_superpixels_checkpoint.csv"
   THROUGHPUT_OUTPUT_PATH: "roman_wfi_geometric_throughput_superpixels.csv"
   SCA_SUMMARY_OUTPUT_PATH: "sca_throughput_summary_df_128by128.csv"
   THROUGHPUT_TABLE_PATH: null

Relative output paths are resolved against the configuration file's directory,
not the terminal's working directory. With no YAML present, built-in relative
paths resolve against the script directory. Output paths must be distinct.

Important settings
~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Configuration key
     - Purpose
   * - ``FILTER``, ``IDEAL_GEOM``, ``THROUGHPUT_GHOSTPATH``
     - Optical model options forwarded to PSFSim. Supported filters and
       ghost-path behavior depend on the installed PSFSim version.
   * - ``THROUGHPUT_RAYBUNDLE_WIDTH_MM``
     - Width of the square entrance-pupil sampling region in millimeters.
   * - ``THROUGHPUT_PIXEL_SIZE_MM``, ``THROUGHPUT_DETECTOR_NPIX``
     - Pixel pitch and detector sidelength used to construct target positions.
   * - ``THROUGHPUT_SUPERPIXEL_NPIX``
     - Tile sidelength in pixels; must divide the detector sidelength exactly.
   * - ``SELECTED_SCAS``
     - ``null`` for all 18 SCAs, or a list of unique IDs from 1 to 18.
   * - ``SUPERPIXEL_STEP``
     - Stride through tile indices along both axes. Does not change tile size.
   * - ``THROUGHPUT_RAYBUNDLE_SIDELENGTH``
     - Final sampling sidelength; the nominal ray count is its square.
   * - ``SOLVER_RAYBUNDLE_SIDELENGTH``
     - Smaller bundle used for seed calibration and field-angle solving.
   * - ``SEED_XAN_MIN``, ``SEED_XAN_MAX``, ``SEED_YAN_MIN``, ``SEED_YAN_MAX``
     - Field-angle calibration limits and bounded solver search domain, in degrees.
   * - ``SEED_GRID_N``
     - Number of calibration points per angular axis; at least 3.
   * - ``FIELD_SOLVER_XTOL``, ``FIELD_SOLVER_FTOL``, ``FIELD_SOLVER_GTOL``
     - SciPy least-squares convergence tolerances.
   * - ``FIELD_SOLVER_MAX_NFEV``
     - Maximum function evaluations specified for the least-squares solver.
   * - ``MAX_ACCEPTABLE_LANDING_ERROR_MM``
     - Final landing diagnostic threshold and solver-residual threshold for
       reusing neighboring seeds. Does not remove output rows.
   * - ``MAX_LOCATIONS``
     - Maximum number of targets, in SCA/y/x order; ``null`` selects the full grid.
   * - ``CHECKPOINT_EVERY``
     - Save after this many newly processed targets; 0 disables periodic saves.
   * - ``PROGRESS_EVERY``
     - Terminal logging interval in processed targets (positive integer).
   * - ``RESUME_FROM_CHECKPOINT``, ``RETRY_FAILED``, ``OVERWRITE``
     - Resume, retry exception-failed traces, or explicitly permit replacement.

Selecting SCAs and sampling density
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To select specific detectors, edit the YAML:

.. code-block:: yaml

   SELECTED_SCAS: [1, 17, 18]
   SUPERPIXEL_STEP: 2

Or pass the equivalent command-line options:

.. code-block:: bash

   python roman_throughput.py --scas 1 17 18 --superpixel-step 2

For default 128 x 128 pixel superpixels and all 18 SCAs:

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Sampling step
     - Locations per SCA
     - Total locations
   * - 1
     - 32 x 32 = 1024
     - 18,432
   * - 2
     - 16 x 16 = 256
     - 4,608
   * - 4
     - 8 x 8 = 64
     - 1,152
   * - 8
     - 4 x 4 = 16
     - 288

To increase pupil sampling to 10,000 nominal rays per final measurement:

.. code-block:: yaml

   THROUGHPUT_RAYBUNDLE_SIDELENGTH: 100

Increasing ray density can reduce sensitivity to discretization of the pupil
and vignetting boundaries, but increases computational cost. Test convergence
with multiple bundle sidelengths before interpreting small throughput changes.

Command-line reference
----------------------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Option
     - Description
   * - ``-h``, ``--help``
     - Show usage and exit.
   * - ``-c PATH``, ``--config PATH``
     - Load a specific YAML file.
   * - ``--scas ID [ID ...]``
     - Override detector selection.
   * - ``--superpixel-step N``
     - Override the tile stride.
   * - ``--max-locations N``
     - Limit the total number of targets.
   * - ``--resume`` / ``--no-resume``
     - Enable or disable checkpoint resumption.
   * - ``--retry-failed`` / ``--no-retry-failed``
     - Enable or disable retrying rows with ``trace_ok=False``; requires resume.
   * - ``--overwrite`` / ``--no-overwrite``
     - Enable or disable replacement of existing outputs on a fresh run.
   * - ``--dry-run``
     - Validate configuration and report grid size without tracing or writing.
   * - ``--verbose``
     - Enable debug logging and exception tracebacks.

Scientific methodology
----------------------

1. **Construct the detector-native grid.** Use the nominal FPA center of each
   selected SCA and add the local x/y offsets of the sampled tile centers.
   Pixel indices are zero-based, and pixel-stop indices are inclusive.
2. **Calibrate the inverse seed model.** Trace a coarse angular grid (9 x 9
   by default) and fit independent XAN and YAN coefficients using the
   quadratic FPA-coordinate basis ``[1, x, y, x*x, x*y, y*y]``. This model
   supplies starting guesses only, not the final optical mapping.
3. **Solve for field angles.** Use bounded ``scipy.optimize.least_squares``
   to minimize the difference between the target FPA coordinates and the
   bundle centroid. Prefer a valid previously solved tile to the left or
   below; otherwise use the quadratic model.
4. **Measure throughput.** Trace the solved field angle with the larger
   pupil bundle. The final centroid uses only open rays with finite FPA
   coordinates. The throughput numerator counts all open rays, regardless
   of centroid-coordinate validity.
5. **Record diagnostics.** Store the solver status, residual, final landing
   error, ray counts, throughput, and any exception for every processed target.
6. **Calculate geometric area and export.** Sort by SCA, superpixel y, and
   superpixel x; write the full table and per-SCA statistics.

For tile index :math:`i`, pixel pitch :math:`p`, tile sidelength :math:`n`,
and detector sidelength :math:`N` in pixels, the local tile-center offset is:

.. math::

   d_i = -\frac{Np}{2} + \left(i+\frac{1}{2}\right)np

Geometric throughput is defined as:

.. math::

   \eta_{\mathrm{geom}} = \frac{N_{\mathrm{open}}}{N_{\mathrm{total}}}

The reported effective geometric entrance-pupil area includes the original
notebook's approximate radial field-angle foreshortening correction. With
XAN and YAN measured in degrees and sampling-square width :math:`W` in mm:

.. math::

   \theta_{\mathrm{deg}} = \sqrt{\mathrm{XAN}^2 + \mathrm{YAN}^2}

.. math::

   A_{\mathrm{geom,mm^2}} = \eta_{\mathrm{geom}} W^2
       \cos\left(\frac{\pi}{180}\theta_{\mathrm{deg}}\right)

.. math::

   A_{\mathrm{geom,m^2}} = 10^{-6} A_{\mathrm{geom,mm^2}}

The final landing error is the Euclidean separation between the requested
FPA target and the final bundle centroid, expressed in millimeters.

Checkpointing and recovery
--------------------------

The script writes an atomic checkpoint CSV periodically and on normal
completion. A keyboard interrupt (Ctrl+C) during calibration or the tracing
loop saves accumulated results and exits with status 130. Abrupt process
termination may lose progress after the last completed checkpoint.

Resume a matching run:

.. code-block:: bash

   python roman_throughput.py --resume

Resume and retry targets whose final processing raised exceptions:

.. code-block:: bash

   python roman_throughput.py --resume --retry-failed

A JSON sidecar (``<checkpoint path>.meta.json``) stores the scientific
configuration, nominal SCA centers, schema version, and a SHA-256 signature.
The script validates these settings and the checkpoint's target coordinates
before reusing rows. Duplicate target keys are rejected.

When resuming:

* Keep the checkpoint CSV and JSON sidecar together and retain the same
  scientific configuration, including filters, SCAs, stride, detector
  geometry, pupil sampling, angle limits, and solver tolerances.
* You may change progress/checkpoint intervals or increase/remove the
  location limit. Do not shrink the target grid below already saved rows.
* Use new checkpoint paths for different scientific configurations.
  Existing notebook checkpoints without the JSON sidecar cannot be resumed
  directly by this script.
* Resume and overwrite are mutually exclusive. Do not run concurrent jobs
  writing to the same checkpoint or output files.
* Retrying failed rows only retries ``trace_ok=False`` rows, not successful
  traces with large landing errors or unsuccessful solver status.

The metadata does not fingerprint the PSFSim installation or its optical
model data. Keep the same PSFSim checkout, model data, and ideally dependency
versions when resuming a scientific run.

Output files
------------

.. list-table::
   :header-rows: 1
   :widths: 58 42

   * - Default file
     - Contents
   * - ``roman_wfi_geometric_throughput_superpixels.csv``
     - Full per-superpixel scientific results.
   * - ``roman_wfi_geometric_throughput_superpixels_checkpoint.csv``
     - Recoverable processing state.
   * - ``roman_wfi_geometric_throughput_superpixels_checkpoint.csv.meta.json``
     - Checkpoint configuration and signature.
   * - ``sca_throughput_summary_df_128by128.csv``
     - Per-SCA statistics for completed traces.

An optional reduced-column table matching the notebook's inspection table can
be enabled by setting:

.. code-block:: yaml

   THROUGHPUT_TABLE_PATH: "throughput_table.csv"

Update the summary filename in the YAML if using a tile size other than
128 x 128 pixels; the default filename does not change automatically.

Full throughput CSV columns
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Category
     - Columns
   * - Detector / tile identification
     - ``sca``, ``superpixel_x``, ``superpixel_y``
   * - Pixel boundaries (zero-based, inclusive)
     - ``pixel_x_start_0idx``, ``pixel_x_stop_0idx``,
       ``pixel_y_start_0idx``, ``pixel_y_stop_0idx``
   * - Pixel centers (zero-based)
     - ``pixel_x_center_0idx``, ``pixel_y_center_0idx``
   * - Local tile offsets (mm)
     - ``dx_from_sca_center_mm``, ``dy_from_sca_center_mm``
   * - Target FPA position (mm)
     - ``target_x_fpa_mm``, ``target_y_fpa_mm``
   * - Solved field angles (degrees)
     - ``xan_deg``, ``yan_deg``
   * - Solver diagnostics
     - ``solver_success``, ``solver_cost``, ``solver_nfev``,
       ``solver_residual_mm``
   * - Final FPA centroid (mm)
     - ``actual_x_fpa_mm``, ``actual_y_fpa_mm``
   * - Final landing diagnostics
     - ``final_landing_error_mm``, ``landing_within_tolerance``
   * - Ray counts and throughput
     - ``n_total_rays``, ``n_open_rays``, ``throughput``,
       ``throughput_percent``
   * - Effective geometric area
     - ``foreshortening_cosine``, ``geometric_area_mm2``,
       ``geometric_area_m2``
   * - Trace diagnostics
     - ``trace_ok``, ``error``

The full table contains 32 columns and retains all processed locations,
including failures.
``throughput`` is a dimensionless fraction; ``throughput_percent`` is that
fraction multiplied by 100. Undefined values are represented by NaN in
Python and generally by empty fields in the CSV.

Per-SCA summary
~~~~~~~~~~~~~~~

The summary contains ``sca``, ``n_sample_locations``,
``mean_throughput_percent``, ``min_throughput_percent``,
``max_throughput_percent``, ``std_throughput_percent``,
``median_landing_error_mm``, and ``max_landing_error_mm``.

As in the original notebook, the aggregation includes rows with
``trace_ok=True``, regardless of solver convergence or landing tolerance.
Standard deviation is the pandas sample standard deviation (ddof=1).
SCAs with no exception-free traces are omitted from the summary.

Interpreting quality flags
~~~~~~~~~~~~~~~~~~~~~~~~~~

``trace_ok``
    Indicates that target processing reached completion without an exception.
    It does not guarantee a converged solution, a finite centroid, or a
    position within the requested landing tolerance.
``solver_success``
    Indicates successful SciPy termination with a valid solver residual, not
    necessarily a sufficiently small residual.
``landing_within_tolerance``
    Indicates that the final centroid lands within the configured distance
    of the target. The default is 0.10 mm (10 nominal pixels).

For scientific comparisons, consider requiring all three flags and finite
throughput and landing-error values. For example:

.. code-block:: python

   import numpy as np
   import pandas as pd

   df = pd.read_csv("roman_wfi_geometric_throughput_superpixels.csv")
   good = df.loc[
       df["trace_ok"]
       & df["solver_success"]
       & df["landing_within_tolerance"]
       & np.isfinite(df["throughput"])
       & np.isfinite(df["final_landing_error_mm"])
   ].copy()

   print(good.groupby("sca")["throughput_percent"].agg(
       ["count", "mean", "std", "min", "max"]
   ))

Using the Python API
--------------------

The ``if __name__ == "__main__"`` guard makes the module importable without
launching a full simulation. Ensure the script directory is on the Python
import path (for example, run a notebook from the same directory).

.. code-block:: python

   import pandas as pd
   from roman_throughput import (
       Config,
       build_targets,
       trace_throughput_field_point,
   )

   cfg = Config(
       FILTER="J",
       IDEAL_GEOM=False,
       SELECTED_SCAS=[18],
       SUPERPIXEL_STEP=4,
       MAX_LOCATIONS=10,
   )

   targets = pd.DataFrame(build_targets(cfg))
   print(targets.head())

   result = trace_throughput_field_point(
       xan=0.1,
       yan=0.2,
       raybundle_sidelength=100,
       cfg=cfg,
   )
   print(result)

Direct ``Config`` construction does not automatically load the YAML, validate
settings, or resolve output paths. Those operations are performed by
``load_config()`` for command-line execution.

Main functions
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 48 52

   * - Function
     - Responsibility
   * - ``load_config()``, ``validate_config()``
     - Load YAML, apply CLI overrides, and check settings.
   * - ``get_fpa_sca_centers()``, ``build_targets()``
     - Define the nominal focal-plane layout and tile targets.
   * - ``trace_throughput_field_point()``
     - Construct a PSFSim ray bundle and measure throughput and centroid.
   * - ``build_inverse_field_angle_seed_model()``
     - Fit the coarse quadratic inverse mapping.
   * - ``predict_field_angle_seed()``
     - Predict an initial field-angle guess.
   * - ``solve_field_angle_for_fpa()``
     - Solve for the field angle of a target FPA position.
   * - ``prepare_checkpoint()``
     - Validate and restore checkpoint state.
   * - ``process_target()``
     - Solve and measure a single target, retaining diagnostics.
   * - ``results_dataframe()``, ``summarize()``
     - Calculate geometric area and aggregate detector statistics.
   * - ``run()``, ``main()``
     - Execute the workflow and provide the CLI entry point.

Assumptions, validation, and troubleshooting
--------------------------------------------

* The nominal SCA-center arrays are embedded in ``get_fpa_sca_centers()``.
  Verify them against the intended PSFSim geometry and SCA numbering before
  production use. Targets use axis-aligned local offsets over the full
  nominal detector width, without additional rotations, distortion
  transforms, or reference-pixel exclusions.
* The default ``IDEAL_GEOM: false`` is an explicit configuration choice;
  change it to match the optical model intended for your experiment.
* Geometric throughput is based on the open-ray fraction in a square
  sampling region. It does not independently model coating transmission,
  quantum efficiency, detector response, or other photometric losses.
* Each superpixel is represented by its center, not by an integral over its
  footprint. The small-angle radial foreshortening approximation is inherited
  from the original notebook.
* The script depends on the private PSFSim ``_RomanRayBundle`` API and its
  ``open`` and ``xyFPA`` arrays. It disables trace-history storage. API changes
  may require corresponding changes in the script.
* Initial development checks covered syntax, configuration, target-grid
  generation, CSV and area calculations, CLI overrides, and checkpoint
  recovery using a mock ray bundle. Actual optical tracing with PSFSim was
  not tested in that environment. Compare real results with the original
  notebook and perform a sampling-convergence test before scientific use.

Common problems
~~~~~~~~~~~~~~~

``ModuleNotFoundError: No module named 'psfsim'``
    Activate the correct environment and install the intended PSFSim checkout.
``Too few valid calibration points`` or rank-deficient seed calibration
    Check PSFSim import/data errors, field-angle bounds, and seed grid density.
    At least six valid, full-rank quadratic calibration points are necessary.
``Checkpoint scientific settings differ``
    Restore the original scientific configuration or use new output paths.
Large final landing errors
    Inspect solver status and residuals. Check the SCA geometry and field-angle
    bounds; assess the effect of solver bundle sampling and solver settings.
Existing output file error
    Choose fresh output paths, resume a compatible checkpoint, or explicitly
    use ``--overwrite`` if replacing prior results is intended.

For additional diagnostics, use ``--verbose``. Exit status 0 denotes normal
completion with at least one exception-free trace (or a successful dry run);
it does not certify all targets. Status 1 indicates an execution error or no
exception-free final traces, and status 130 indicates a caught keyboard
interrupt. Invalid CLI arguments normally exit with status 2.
