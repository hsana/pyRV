"""Broadening kernels on a uniform velocity grid (rotation with linear limb darkening, Gaussian LSF).

Kernel weights are integrated over each velocity bin with closed-form CDFs so the broadened profile
depends *smoothly* on vsini and R (important for gradient-based fitting).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import erf

from .constants import FWHM_TO_SIGMA


def _rot_cdf(x, eps):
    x = np.clip(x, -1.0, 1.0)
    a = x * np.sqrt(np.clip(1.0 - x * x, 0.0, None)) + np.arcsin(x)
    return (1.0 - eps) * a + 0.5 * np.pi * eps * (x - x ** 3 / 3.0)


def rotation_kernel(vsini, dv, eps=0.3):
    """Discrete rotational broadening kernel (Gray 2005, linear limb darkening), sum = 1."""
    if vsini < 1e-3 * dv:
        return np.array([1.0])
    nh = int(np.ceil(vsini / dv + 0.5))
    v = np.arange(-nh, nh + 1) * dv
    hi = _rot_cdf((v + 0.5 * dv) / vsini, eps)
    lo = _rot_cdf((v - 0.5 * dv) / vsini, eps)
    k = hi - lo
    return k / k.sum()


def gaussian_kernel_kms(sigma_kms, dv):
    """Discrete Gaussian kernel of standard deviation ``sigma_kms``, sum = 1."""
    if sigma_kms < 0.05 * dv:
        return np.array([1.0])
    nh = int(np.ceil(5.0 * sigma_kms / dv)) + 1
    v = np.arange(-nh, nh + 1) * dv
    s = sigma_kms * np.sqrt(2.0)
    k = 0.5 * (erf((v + 0.5 * dv) / s) - erf((v - 0.5 * dv) / s))
    return k / k.sum()


def instrument_kernel(resolution, dv, c_kms):
    """Gaussian LSF for resolving power R = lambda / FWHM."""
    sigma_kms = c_kms / (resolution / 1.0) * FWHM_TO_SIGMA
    return gaussian_kernel_kms(sigma_kms, dv)


def broaden(depth, dv, vsini, resolution=None, eps=0.3, c_kms=299792.458, vmac=0.0):
    """Convolve ``depth`` (uniform velocity grid, step ``dv``) with rotation (+ instrument, + Gaussian macro)."""
    k = rotation_kernel(vsini, dv, eps)
    if resolution:
        k = np.convolve(k, instrument_kernel(resolution, dv, c_kms))
    if vmac > 0:
        k = np.convolve(k, gaussian_kernel_kms(vmac, dv))
    if k.size == 1:
        return depth.copy()
    return fftconvolve(depth, k, mode="same")
