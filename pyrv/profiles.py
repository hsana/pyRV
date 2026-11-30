"""Analytic line profiles (unit peak) and their equivalent widths.

Corrected conventions (default)
    G : ``fwhm`` is the Gaussian FWHM.
    L : ``fwhm`` is the Lorentzian FWHM.
    V : ``fwhm`` is the Gaussian FWHM, ``fwhm_l`` the Lorentzian FWHM.

Legacy conventions (RVmeas8.pro, ``legacy=True``)
    sigma = fwhm / 2.3548 for every profile type.
    G : Gaussian of standard deviation sigma.
    L : Lorentzian with HWHM = sigma (i.e. Lorentzian FWHM = 2 * fwhm / 2.3548).
    V : IDL ``voigt(a, u)`` with ``u = dx / sigma`` and ``a = gamma / sigma``: the Gaussian part is
        exp(-(dx/sigma)^2), i.e. standard deviation sigma/sqrt(2); ``gamma`` (parameter ``fwhm_l``,
        the old VOIGT_GAMMA) is the Lorentzian HWHM in the same units as dx.
"""
from __future__ import annotations

import numpy as np
from scipy.special import wofz

from .constants import FWHM_TO_SIGMA, FWHM_TO_SIGMA_LEGACY

SQRT2 = np.sqrt(2.0)
SQRT2PI = np.sqrt(2.0 * np.pi)


def gaussian(dx, sigma):
    return np.exp(-0.5 * (dx / sigma) ** 2)


def lorentzian(dx, gamma):
    return gamma ** 2 / (dx ** 2 + gamma ** 2)


def voigt_unit(dx, sigma_g, gamma_l):
    """Voigt profile (Gaussian std ``sigma_g`` convolved with Lorentzian HWHM ``gamma_l``), peak = 1."""
    s = sigma_g * SQRT2
    y = gamma_l / s
    v = wofz(dx / s + 1j * y).real
    peak = wofz(1j * y).real
    return v / peak


def _k(legacy):
    return FWHM_TO_SIGMA_LEGACY if legacy else FWHM_TO_SIGMA


def profile(kind, dx, w1, w2=None, legacy=False):
    """Unit-peak profile of type ``kind`` ('G','L','V') evaluated at offsets ``dx`` from the centre."""
    k = _k(legacy)
    if kind == "G":
        return gaussian(dx, w1 * k)
    if kind == "L":
        gamma = w1 * k if legacy else 0.5 * w1
        return lorentzian(dx, gamma)
    if kind == "V":
        if legacy:
            return voigt_unit(dx, w1 * k / SQRT2, w2)
        return voigt_unit(dx, w1 * k, 0.5 * w2)
    raise ValueError("unknown profile kind %r" % kind)


def equivalent_width(kind, ampl, w1, w2=None, legacy=False):
    """Analytic area of ``ampl * profile`` (in the units of dx)."""
    k = _k(legacy)
    if kind == "G":
        return ampl * w1 * k * SQRT2PI
    if kind == "L":
        gamma = w1 * k if legacy else 0.5 * w1
        return ampl * np.pi * gamma
    if kind == "V":
        if legacy:
            sg, gam = w1 * k / SQRT2, w2
        else:
            sg, gam = w1 * k, 0.5 * w2
        y = gam / (sg * SQRT2)
        return ampl * sg * SQRT2PI / wofz(1j * y).real
    raise ValueError("unknown profile kind %r" % kind)


def legacy_equivalent_width(ampl, fwhm):
    """What RVmeas8's print_results2 reports for every analytic profile type."""
    return ampl * (fwhm * FWHM_TO_SIGMA_LEGACY) * SQRT2PI


# ---------------------------------------------------------------------------------------------
# analytic derivatives (used by the analytic Jacobian)
# ---------------------------------------------------------------------------------------------
def profile_grad(kind, dx, w1, w2=None, legacy=False):
    """Unit-peak profile and its partial derivatives: returns (u, du/ddx, du/dw1, du/dw2).

    ``du/dw2`` is None unless ``kind == 'V'``.  Conventions as in :func:`profile`."""
    k = _k(legacy)
    if kind == "G":
        sig = w1 * k
        u = gaussian(dx, sig)
        du_dx = -dx / sig ** 2 * u
        du_dw1 = u * dx ** 2 / (sig ** 2 * w1)
        return u, du_dx, du_dw1, None
    if kind == "L":
        dg_dw = k if legacy else 0.5
        g = w1 * dg_dw
        den = dx ** 2 + g ** 2
        u = g ** 2 / den
        du_dx = -2.0 * dx * g ** 2 / den ** 2
        du_dg = 2.0 * g * dx ** 2 / den ** 2
        return u, du_dx, du_dg * dg_dw, None
    if kind == "V":
        if legacy:
            dsg_dw1, dg_dw2 = k / SQRT2, 1.0
            sg, g = w1 * dsg_dw1, w2
        else:
            dsg_dw1, dg_dw2 = k, 0.5
            sg, g = w1 * k, 0.5 * w2
        s = sg * SQRT2
        z = (dx + 1j * g) / s
        wz = wofz(z)
        dwz = -2.0 * z * wz + 2j / np.sqrt(np.pi)            # w'(z)
        y = g / s
        w0 = wofz(1j * y)
        dw0 = -2.0 * (1j * y) * w0 + 2j / np.sqrt(np.pi)
        K, Pk = wz.real, w0.real
        dK_dx = dwz.real / s
        dK_dg = (dwz * 1j / s).real
        dK_ds = (-dwz * z / s).real
        dPk_dg = (dw0 * 1j / s).real
        dPk_ds = (dw0 * (-1j * y / s)).real
        u = K / Pk
        du_dx = dK_dx / Pk
        du_dg = dK_dg / Pk - K * dPk_dg / Pk ** 2
        du_ds = dK_ds / Pk - K * dPk_ds / Pk ** 2
        return u, du_dx, du_ds * SQRT2 * dsg_dw1, du_dg * dg_dw2
    raise ValueError("unknown profile kind %r" % kind)
