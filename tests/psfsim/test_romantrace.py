import numpy as np
import pytest
from psfsim import geometric_throughput, romantrace


def test_romantrace():
    """Test function for romantrace."""
    rb = romantrace.demo(writefiles=False)
    coefs = rb.fit("u_from_xyi")
    print(coefs)

    assert rb.sca == 9  # check that we landed on the right chip

    # scale matrix per pixel (1 pix = 0.01 mm, inverted)
    m = -coefs["Slope"] * 648000.0 / np.pi * 0.01
    assert 0.1055 < m[0, 0] < 0.1075
    assert -0.0035 < m[0, 1] < -0.0015
    assert -0.0035 < m[1, 0] < -0.0015
    assert 0.102 < m[1, 1] < 0.104
    assert -0.182 < coefs["Intercept"][0] < -0.180
    assert -0.320 < coefs["Intercept"][1] < -0.317

    # these shouldn't work
    with pytest.raises(AttributeError):
        coefs = rb.fit("xyfpa_from_u")
    with pytest.raises(ValueError):
        coefs = rb.fit("6,7")

    # this should enable xyfpa_from_u
    rb = romantrace.demo(writefiles=False, savexy=True)
    coefs = rb.fit("xyfpa_from_u")
    print(coefs)
    assert np.all(np.abs(coefs["Slope"]) < 0.08)  # less than 80 microns from best focus
    # where the rays land
    assert -133.1 < coefs["Intercept"][0] < -132.8
    assert -72.6 < coefs["Intercept"][1] < -72.4


def test_romantrace_exceptions():
    """Test that exceptions are raised correctly."""

    # This was failing silently before --- now making sure it works.
    with pytest.raises(ValueError):
        romantrace.RomanRayBundle(
            xan=0.0,
            yan=0.0,
            N=128,
            usefilter="W",
            wl=1.29e-3,
            width=2500.0,
            ovsamp=3,
            a_lanczos=2,
            errs=np.zeros(130),
        )


def test_lanczos_weight():
    """Test the Lanczos interpolation weight calculation function."""
    # Test at origin
    w_origin = romantrace._lanczos_weight(0.0, 0.0, a=3)
    assert w_origin == 1.0

    # Test outside the 'a' boundary
    w_outside = romantrace._lanczos_weight(3.0, 0.0, a=3)
    assert w_outside == 0.0

    # Test intermediate value using numpy available via romantrace
    w_mid = romantrace._lanczos_weight(0.5, 0.0, a=3)
    expected = np.sinc(0.5) * np.sinc(0.5 / 3.0)
    assert np.isclose(w_mid, expected)


def test_RomanRayBundle_lanczos():
    """Test RomanRayBundle creation utilizing the Lanczos interpolation logic."""
    N = 16
    rb = romantrace.RomanRayBundle(
        xan=0.0, yan=0.0, N=N, usefilter="W", wl=1.29e-3, hasE=True, width=2500.0, ovsamp=3, a_lanczos=2
    )

    # Check resulting property shapes and types
    assert rb.open.shape == (N, N)
    assert rb.x_out.shape == (2,)

    # Verify fractional open logic outputs valid weights within [0.0, 1.0] tolerance
    assert np.all(rb.open >= -1e-10)
    assert np.all(rb.open <= 1.0 + 1e-10)


def test_apply_lanczos_reweighting():
    """Test the application of Lanczos reweighting to a RomanRayBundle."""
    # Create a simple low-res aperture (all ones)
    RB_open_lowres = np.ones((8, 8), dtype=np.float64)

    # Create synthetic high-res data for boundary cells
    num_bdy = 4
    ovsamp = 2
    RB_open_hires = np.ones(num_bdy * ovsamp * ovsamp, dtype=np.float64) * 0.8

    # Define boundary cells (corners of the grid)
    bdycells = (np.array([1, 1, 6, 6]), np.array([1, 6, 1, 6]))

    # Apply reweighting
    a_lanczos = 2
    new_values = romantrace._apply_lanczos_reweighting(
        RB_open_lowres,
        RB_open_hires,
        bdycells,
        ovsamp,
        a_lanczos,
    )

    # Assertions
    assert new_values.shape == (num_bdy,), f"Expected shape ({num_bdy},), got {new_values.shape}"
    assert np.allclose(new_values, 0.8, atol=0.1), "Values should be close to 0.8"


def test_RomanRayBundle_siaf():
    """Test RomanRayBundle against SIAF."""

    rb = romantrace.RomanRayBundle(
        xan=4.021932898945959067e-01,
        yan=8.755738034043364371e-02,
        N=32,
        usefilter="H",
        wl=1.58e-3,
        cycle=261021,
    )
    assert rb.sca == 18
    assert np.abs(rb.x_out[0] - 133.08) < 0.005
    assert np.abs(rb.x_out[1] + 30.62) < 0.005


def test_geometric():
    """Tests for the geometric area."""

    areas = []
    for sca in range(1, 19):
        s = f"{sca:2d}   "
        for j in range(9):
            x = 4087 * (j % 3) / 2.0
            y = 4087 * (j // 3) / 2.0
            a = geometric_throughput.geomarea_from_chip(sca, x, y, 128, 10, "J")
            s += f"{a/1.0e6:6.4f} "
            areas.append(a)
        print(s)
    area_arr = np.array(areas).reshape((18, 9))
    assert np.allclose(
        area_arr / 1.0e6,
        np.array(
            [
                [
                    3.5564,
                    3.5557,
                    3.5561,
                    3.5496,
                    3.5564,
                    3.5511,
                    3.5648,
                    3.5595,
                    3.5500,
                ],
                [
                    3.5576,
                    3.5591,
                    3.5614,
                    3.5603,
                    3.5614,
                    3.5629,
                    3.5564,
                    3.5610,
                    3.5553,
                ],
                [
                    3.5591,
                    3.5576,
                    3.5507,
                    3.5595,
                    3.5622,
                    3.5557,
                    3.5583,
                    3.5603,
                    3.5610,
                ],
                [
                    3.5557,
                    3.5511,
                    3.5423,
                    3.5477,
                    3.5439,
                    3.5339,
                    3.5416,
                    3.5385,
                    3.5275,
                ],
                [
                    3.5606,
                    3.5439,
                    3.5217,
                    3.5603,
                    3.5446,
                    3.5278,
                    3.5545,
                    3.5503,
                    3.5416,
                ],
                [
                    3.5522,
                    3.5416,
                    3.5179,
                    3.5568,
                    3.5408,
                    3.5217,
                    3.5622,
                    3.5442,
                    3.5210,
                ],
                [
                    3.5316,
                    3.5183,
                    3.5084,
                    3.5271,
                    3.5233,
                    3.5049,
                    3.5282,
                    3.5194,
                    3.5099,
                ],
                [
                    3.5217,
                    3.5149,
                    3.4977,
                    3.5412,
                    3.5202,
                    3.5019,
                    3.5362,
                    3.5175,
                    3.5042,
                ],
                [
                    3.5187,
                    3.4969,
                    3.4908,
                    3.5175,
                    3.4981,
                    3.4882,
                    3.5202,
                    3.5076,
                    3.4973,
                ],
                [
                    3.5545,
                    3.5553,
                    3.5564,
                    3.5515,
                    3.5564,
                    3.5511,
                    3.5507,
                    3.5603,
                    3.5660,
                ],
                [
                    3.5606,
                    3.5591,
                    3.5576,
                    3.5606,
                    3.5603,
                    3.5599,
                    3.5545,
                    3.5595,
                    3.5568,
                ],
                [
                    3.5496,
                    3.5572,
                    3.5587,
                    3.5549,
                    3.5606,
                    3.5595,
                    3.5595,
                    3.5606,
                    3.5576,
                ],
                [
                    3.5374,
                    3.5484,
                    3.5553,
                    3.5305,
                    3.5419,
                    3.5480,
                    3.5252,
                    3.5374,
                    3.5419,
                ],
                [
                    3.5179,
                    3.5404,
                    3.5587,
                    3.5240,
                    3.5419,
                    3.5591,
                    3.5381,
                    3.5492,
                    3.5530,
                ],
                [
                    3.5156,
                    3.5385,
                    3.5515,
                    3.5202,
                    3.5400,
                    3.5568,
                    3.5187,
                    3.5416,
                    3.5599,
                ],
                [
                    3.5027,
                    3.5133,
                    3.5290,
                    3.5007,
                    3.5183,
                    3.5248,
                    3.5049,
                    3.5160,
                    3.5259,
                ],
                [
                    3.4927,
                    3.5072,
                    3.5164,
                    3.4966,
                    3.5149,
                    3.5366,
                    3.4996,
                    3.5145,
                    3.5336,
                ],
                [
                    3.4874,
                    3.4924,
                    3.5156,
                    3.4836,
                    3.4943,
                    3.5145,
                    3.4927,
                    3.5019,
                    3.5156,
                ],
            ]
        ),
        atol=1.0e-3,
    )
    print("")

    areas = []
    for sca in range(1, 19):
        s = f"{sca:2d}   "
        for j in range(9):
            x = 4087 * (j % 3) / 2.0
            y = 4087 * (j // 3) / 2.0
            a = geometric_throughput.geomarea_from_chip(sca, x, y, 128, 10, "K")
            s += f"{a/1.0e6:6.4f} "
            areas.append(a)
        print(s)
    area_arr = np.array(areas).reshape((18, 9))
    assert np.allclose(
        area_arr / 1.0e6,
        np.array(
            [
                [
                    3.3268,
                    3.3188,
                    3.2856,
                    3.3054,
                    3.3104,
                    3.2940,
                    3.2814,
                    3.2837,
                    3.2772,
                ],
                [
                    3.2967,
                    3.2780,
                    3.2566,
                    3.3169,
                    3.3066,
                    3.2829,
                    3.3302,
                    3.3207,
                    3.2860,
                ],
                [
                    3.2097,
                    3.1887,
                    3.1666,
                    3.2528,
                    3.2387,
                    3.2108,
                    3.2925,
                    3.2722,
                    3.2497,
                ],
                [
                    3.2909,
                    3.2528,
                    3.2001,
                    3.2784,
                    3.2452,
                    3.1994,
                    3.2635,
                    3.2368,
                    3.1937,
                ],
                [
                    3.2646,
                    3.2135,
                    3.1700,
                    3.2742,
                    3.2291,
                    3.1925,
                    3.2845,
                    3.2413,
                    3.2024,
                ],
                [
                    3.1818,
                    3.1502,
                    3.0987,
                    3.2253,
                    3.1891,
                    3.1376,
                    3.2562,
                    3.2089,
                    3.1605,
                ],
                [
                    3.1921,
                    3.1361,
                    3.0857,
                    3.1864,
                    3.1384,
                    3.0888,
                    3.1700,
                    3.1326,
                    3.0922,
                ],
                [
                    3.1757,
                    3.1277,
                    3.0655,
                    3.1948,
                    3.1349,
                    3.0777,
                    3.1925,
                    3.1349,
                    3.0846,
                ],
                [
                    3.1307,
                    3.0708,
                    3.0163,
                    3.1536,
                    3.0998,
                    3.0460,
                    3.1700,
                    3.1235,
                    3.0643,
                ],
                [
                    3.2848,
                    3.3184,
                    3.3268,
                    3.2917,
                    3.3108,
                    3.3066,
                    3.2776,
                    3.2825,
                    3.2822,
                ],
                [
                    3.2555,
                    3.2784,
                    3.2963,
                    3.2806,
                    3.3077,
                    3.3176,
                    3.2860,
                    3.3195,
                    3.3314,
                ],
                [
                    3.1666,
                    3.1883,
                    3.2085,
                    3.2104,
                    3.2379,
                    3.2516,
                    3.2490,
                    3.2722,
                    3.2932,
                ],
                [
                    3.1994,
                    3.2497,
                    3.2906,
                    3.1979,
                    3.2436,
                    3.2761,
                    3.1914,
                    3.2364,
                    3.2635,
                ],
                [
                    3.1673,
                    3.2131,
                    3.2612,
                    3.1891,
                    3.2272,
                    3.2734,
                    3.2017,
                    3.2429,
                    3.2841,
                ],
                [
                    3.0975,
                    3.1483,
                    3.1807,
                    3.1380,
                    3.1895,
                    3.2246,
                    3.1597,
                    3.2085,
                    3.2555,
                ],
                [
                    3.0857,
                    3.1342,
                    3.1910,
                    3.0884,
                    3.1357,
                    3.1864,
                    3.0895,
                    3.1326,
                    3.1685,
                ],
                [
                    3.0651,
                    3.1254,
                    3.1727,
                    3.0750,
                    3.1342,
                    3.1937,
                    3.0838,
                    3.1338,
                    3.1910,
                ],
                [
                    3.0148,
                    3.0701,
                    3.1296,
                    3.0415,
                    3.0964,
                    3.1517,
                    3.0617,
                    3.1185,
                    3.1700,
                ],
            ]
        ),
        atol=1.0e-3,
    )

    # diffuser
    pattern = np.zeros(18)
    for sca in range(1, 19):
        c = geometric_throughput.costheta_r2_s2(sca, 2043.5, 2043.5)
        pattern[sca - 1] = c
    print(np.round(pattern, 5))
    assert np.allclose(
        pattern[:9],
        np.array([2.16547, 2.04984, 1.91924, 2.14461, 2.03763, 1.91457, 2.10458, 2.01763, 1.91142]),
        atol=1.0e-3,
    )
    assert np.allclose(pattern[:9], pattern[-9:], atol=1.0e-3)

    # normalized areas
    areas = []
    for sca in range(1, 19):
        s = f"{sca:2d}   "
        for j in range(9):
            x = 4087 * (j % 3) / 2.0
            y = 4087 * (j // 3) / 2.0
            a = geometric_throughput.geomarea_from_chip(sca, x, y, 128, 10, "K", norm=True)
            s += f"{a/1.0e6:6.4f} "
            areas.append(a)
        print(s)
    area_arr2 = np.array(areas).reshape((18, 9))
    assert 0.995 < np.amin(area_arr2 / area_arr) < 1.0
    assert 1.2 < np.amax(area_arr2 / area_arr) < 1.22
