import numpy as np
from scipy.integrate import quad
from scipy.special import voigt_profile, wofz

from pyrv import profiles as P
from pyrv.kernels import rotation_kernel, instrument_kernel, broaden
from pyrv.grids import vacuum_to_air, air_to_vacuum


def test_voigt_matches_scipy():
    x = np.linspace(-5, 5, 201)
    sg, g = 0.7, 0.4
    ref = voigt_profile(x, sg, g) / voigt_profile(0.0, sg, g)
    assert np.allclose(P.voigt_unit(x, sg, g), ref, rtol=1e-10)


def test_peak_is_one_and_limits():
    x = np.array([0.0])
    for kind in "GLV":
        assert np.allclose(P.profile(kind, x, 1.0, 0.5), 1.0)
    # V with tiny Lorentz width -> Gaussian; fwhm conventions (corrected)
    x = np.linspace(-3, 3, 101)
    assert np.allclose(P.profile("V", x, 1.0, 1e-6), P.profile("G", x, 1.0), atol=1e-4)
    # half max at +- fwhm/2
    assert np.isclose(P.profile("G", 0.5, 1.0), 0.5, atol=1e-6)
    assert np.isclose(P.profile("L", 0.5, 1.0), 0.5, atol=1e-12)


def test_equivalent_width_matches_numeric_integral():
    for legacy in (False, True):
        for kind, w2 in (("G", None), ("L", None), ("V", 0.6)):
            f = lambda x: 0.3 * P.profile(kind, x, 1.1, w2, legacy)
            num = quad(f, -400, 400, points=[0.0], limit=400)[0]
            ana = P.equivalent_width(kind, 0.3, 1.1, w2, legacy)
            tol = 5e-3 if kind in "LV" else 1e-6     # Lorentzian wings beyond the integration range
            assert abs(num - ana) / ana < tol, (kind, legacy, num, ana)


def test_legacy_voigt_follows_idl_convention():
    # IDL: H = voigt(a, u), u = dx/sigma, a = gamma/sigma, normalised by voigt(a, 0)
    dx = np.linspace(-4, 4, 41)
    fwhm, gamma = 1.3, 0.35
    sigma = fwhm / 2.3548
    u, a = dx / sigma, gamma / sigma
    ref = wofz(u + 1j * a).real / wofz(1j * a).real
    assert np.allclose(P.profile("V", dx, fwhm, gamma, legacy=True), ref, rtol=1e-10)


def test_rotation_kernel_normalised_and_smooth():
    for v in (0.0, 0.2, 5.0, 37.3, 300.0):
        k = rotation_kernel(v, 0.5, 0.3)
        assert np.isclose(k.sum(), 1.0)
        assert np.allclose(k, k[::-1])
    # variance of a rotational profile (eps=0): <x^2> = vsini^2 / 4
    k = rotation_kernel(100.0, 0.5, 0.0)
    v = (np.arange(k.size) - k.size // 2) * 0.5
    assert np.isclose(np.sum(k * v ** 2), 100.0 ** 2 / 4, rtol=1e-3)
    # smoothness w.r.t. vsini (no jumps larger than a small bound)
    d = np.array([broaden(np.exp(-0.5 * (np.arange(-400, 401) * 0.5 / 8.0) ** 2), 0.5, v, None, 0.3)[400]
                  for v in np.linspace(40, 41, 40)])
    assert np.max(np.abs(np.diff(d))) < 1e-3


def test_instrument_kernel_fwhm():
    k = instrument_kernel(40000.0, 0.25, 299792.458)
    v = (np.arange(k.size) - k.size // 2) * 0.25
    sigma = np.sqrt(np.sum(k * v ** 2))
    assert np.isclose(sigma * 2.3548, 299792.458 / 40000.0, rtol=2e-3)


def test_air_vacuum_roundtrip_and_value():
    assert abs(vacuum_to_air(5000.0) - 4998.6) < 0.05     # n = 1.000278
    lam = np.array([3800.0, 4500.0, 6600.0])
    assert np.allclose(air_to_vacuum(vacuum_to_air(lam)), lam, atol=1e-6)
