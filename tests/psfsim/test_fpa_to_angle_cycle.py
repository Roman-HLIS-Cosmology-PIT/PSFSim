"""Tests for the FPA -> field angle search with a cycle's offsets (and its use in GeometricOptics)."""

import numpy as np
import pytest
from psfsim import wfi_coordinate_transformations as wct
from psfsim.opticspsf import GeometricOptics
from psfsim.romantrace import _RomanRayBundle

# (SCA, SCA x, SCA y in mm): a center, a corner region and an off-center point
POSITIONS = [(1, 0.0, 0.0), (9, 18.0, -18.0), (16, -15.0, 10.0)]


@pytest.mark.parametrize("cycle", [10, 261021])
@pytest.mark.parametrize("sca, scax, scay", POSITIONS)
def test_angle_lands_on_position_with_offsets(cycle, sca, scax, scay):
    """Tracing from the angle found, with the same cycle and SCA, lands on the requested position."""

    fpapos = wct.from_sca_to_fpa(sca, scax, scay)
    xan, yan = wct.from_fpa_to_angle(fpapos, use_filter="H", cycle=cycle, force_sca=sca)
    xpos = _RomanRayBundle(xan, yan, 16, "H", cycle=cycle, force_sca=sca).x_out
    assert np.hypot(xpos[0] - fpapos[0], xpos[1] - fpapos[1]) < 1.0e-4  # mm (0.1 µm)

    # the offsets matter: the angle found without them lands well away from the position
    xan0, yan0 = wct.from_fpa_to_angle(fpapos, use_filter="H")
    xpos0 = _RomanRayBundle(xan0, yan0, 16, "H", cycle=cycle, force_sca=sca).x_out
    assert np.hypot(xpos0[0] - fpapos[0], xpos0[1] - fpapos[1]) > 0.1  # mm


@pytest.mark.parametrize("cycle", [10, 261021])
@pytest.mark.parametrize("sca, scax, scay", POSITIONS)
def test_round_trip_with_offsets(cycle, sca, scax, scay):
    """FPA position -> field angle -> FPA position with the same cycle and SCA gives the position back."""

    fpapos = wct.from_sca_to_fpa(sca, scax, scay)
    xan, yan = wct.from_fpa_to_angle(fpapos, use_filter="H", cycle=cycle, force_sca=sca)
    xfpa, yfpa = wct.from_angle_to_fpa(xan, yan, use_filter="H", cycle=cycle, force_sca=sca)
    assert np.hypot(xfpa - fpapos[0], yfpa - fpapos[1]) < 1.0e-4  # mm (0.1 µm)


def test_default_is_unchanged():
    """cycle=0 (the default) without force_sca gives the same angle as before the change."""

    fpapos = wct.from_sca_to_fpa(5, 3.0, -4.0)
    assert wct.from_fpa_to_angle(fpapos, use_filter="H") == wct.from_fpa_to_angle(
        fpapos, use_filter="H", cycle=0, force_sca=None
    )


@pytest.mark.parametrize("cycle", [10, 261021])
def test_geometric_optics_uses_cycle(cycle):
    """GeometricOptics finds its field angle with its own cycle and SCA."""

    sca, scax, scay = 16, -15.0, 10.0
    optics = GeometricOptics(sca, scax, scay, wavelength=1.58, use_filter="H", ulen=128, cycle=cycle)
    xan, yan = wct.from_fpa_to_angle(
        wct.from_sca_to_fpa(sca, scax, scay), wavelength=1.58, use_filter="H", cycle=cycle, force_sca=sca
    )
    assert optics.xan == pytest.approx(xan, abs=1.0e-12)
    assert optics.yan == pytest.approx(yan, abs=1.0e-12)
