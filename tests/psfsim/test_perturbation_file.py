"""Tests for the released cycle 261021 coefficient file."""

from psfsim.basis import basis_set_cy261021
from psfsim.perturbations import cycle261021_perturbations


def test_cycle261021_file_matches_its_basis():
    """The released cycle 261021 file has one coefficient per mode of basis_set_cy261021, in every filter."""

    for use_filter in "HRZYJFKW":
        assert cycle261021_perturbations(use_filter).shape == (basis_set_cy261021.N,)
