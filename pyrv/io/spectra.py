"""Spectrum readers, selected by the ``readmode`` column of the setup file.

mode  content
 1    FITS 1-D image ``<path>.fits`` (CRVAL1/CDELT1/CRPIX1), error = 1/S2N
 2    FITS table ext 1 ``<path>.fits`` with columns wave (nm), flux, error
 3    ASCII ``wave flux``; error = 1/S2N; HJD = tag
 4    ASCII ``index wave flux [err]``; error column used when S2N <= 0
 5    like 1 but ``<path>`` is the full file name
 7    FITS table ext 1 ``<path>.fits``: wavelength, norm_sky_sub_cr, scaled_err_spec
 8    FITS table ext 13 ``<path>.fits``: eff_wave, corr_spec, error = 1/S2N
10    X-shooter ``<path>_{UVB,VIS,NIR}_norm.fits`` merged, wavelength nm -> A
11    X-shooter ``<path>_uvb.fits``
12    HERMES normalised FITS (ext 'SPECTRUM': WAVELENGTH, FLUX_NORM); HJD from header; S2N from setup
      (S2N <= 0: header SNR65)
Modes 0 and 6 (instrument specific in RVmeas8) are not implemented.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Spectrum:
    wave: np.ndarray
    flux: np.ndarray
    err: np.ndarray
    hjd: float = float("nan")
    name: str = ""


def _fits():
    from astropy.io import fits
    return fits


def _linear_wave(hdr, n):
    start, step, rpix = hdr["CRVAL1"], hdr["CDELT1"], hdr.get("CRPIX1", 1.0)
    return start + np.arange(n) * step - (rpix - 1.0) * step


def _hjd_header(hdr, keys=("HJD-MID", "HJD", "BJD")):
    for k in keys:
        if k in hdr:
            try:
                return float(hdr[k])
            except (TypeError, ValueError):
                pass
    return float("nan")


def _tag_hjd(tag):
    try:
        return float(tag)
    except (TypeError, ValueError):
        return float("nan")


def _err_from_snr(flux, snr):
    if snr <= 0:
        raise ValueError("S2N must be > 0 for this readmode")
    return np.full(len(flux), 1.0 / snr)


def read_spectrum(path: str, mode: int, snr: float, tag: str = "") -> Spectrum:
    fits = _fits()
    if mode in (1, 5):
        fn = path + ".fits" if mode == 1 else path
        with fits.open(fn) as h:
            flux = np.asarray(h[0].data, dtype=float)
            wave = _linear_wave(h[0].header, flux.size)
            hjd = _hjd_header(h[0].header, ("HJD-MID",))
        return Spectrum(wave, flux, _err_from_snr(flux, snr), hjd, path)
    if mode == 2:
        with fits.open(path + ".fits") as h:
            d = h[1].data
            return Spectrum(np.asarray(d["wave"], float) * 10.0, np.asarray(d["flux"], float),
                            np.asarray(d["error"], float), _hjd_header(h[0].header, ("HJD-MID",)), path)
    if mode == 3:
        a = np.loadtxt(path, comments="#", usecols=(0, 1), ndmin=2)
        return Spectrum(a[:, 0], a[:, 1], _err_from_snr(a[:, 1], snr), _tag_hjd(tag), path)
    if mode == 4:
        if snr <= 0:
            a = np.loadtxt(path, comments="#", usecols=(0, 1, 2, 3), ndmin=2)
            return Spectrum(a[:, 1], a[:, 2], a[:, 3], _tag_hjd(tag), path)
        a = np.loadtxt(path, comments="#", usecols=(0, 1, 2), ndmin=2)
        return Spectrum(a[:, 1], a[:, 2], _err_from_snr(a[:, 2], snr), _tag_hjd(tag), path)
    if mode == 7:
        with fits.open(path + ".fits") as h:
            d = h[1].data
            return Spectrum(np.asarray(d["wavelength"], float), np.asarray(d["norm_sky_sub_cr"], float),
                            np.asarray(d["scaled_err_spec"], float), _hjd_header(h[0].header, ("HJD-MID",)), path)
    if mode == 8:
        with fits.open(path + ".fits") as h:
            d = h[13].data
            flux = np.asarray(d["corr_spec"], float)
            return Spectrum(np.asarray(d["eff_wave"], float), flux, _err_from_snr(flux, snr),
                            _hjd_header(h[0].header, ("HJD-MID",)), path)
    if mode in (10, 11):
        files = [path + "_%s_norm.fits" % a for a in ("UVB", "VIS", "NIR")] if mode == 10 \
            else [path + "_uvb.fits"]
        wave = flux = None
        hjd = float("nan")
        for fn in files:
            with fits.open(fn) as h:
                f = np.asarray(h[0].data, dtype=float)
                w = _linear_wave(h[0].header, f.size)
                hjd = _hjd_header(h[0].header, ("HJD-MID",))
            if wave is None:
                wave, flux = w, f
            else:
                sel = w > wave.max()
                wave, flux = np.concatenate([wave, w[sel]]), np.concatenate([flux, f[sel]])
        wave = wave * 10.0     # nm -> A
        return Spectrum(wave, flux, _err_from_snr(flux, snr), hjd, path)
    if mode == 12:
        fn = path
        if fn.lower().endswith((".txt", ".dat")):
            a = np.loadtxt(fn, comments="#", usecols=(0, 1), ndmin=2)
            return Spectrum(a[:, 0], a[:, 1], _err_from_snr(a[:, 1], snr), _tag_hjd(tag), fn)
        with fits.open(fn) as h:
            d = h["SPECTRUM"].data
            hdr = h[0].header
            if snr <= 0:
                snr = float(hdr.get("SNR65", hdr.get("SNR50", 0.0)))
            wave = np.asarray(d["WAVELENGTH"], float)
            flux = np.asarray(d["FLUX_NORM"], float)
            return Spectrum(wave, flux, _err_from_snr(flux, snr), _hjd_header(hdr), fn)
    raise NotImplementedError("readmode %d is not implemented (see pyrv/io/spectra.py)" % mode)


def rebin_boxcar(wave, flux, err, s: int):
    """Inverse-variance weighted boxcar of ``s`` pixels (RVmeas8 /xsmooth); trailing pixels are dropped.

    NB: assumes uncorrelated pixels.  For oversampled / resampled spectra the formal error of the rebinned
    pixels is then too small (see ``errors`` in the results, which are rescaled by sqrt(chi2_red))."""
    if s <= 1:
        return wave, flux, err
    n = (len(wave) // s) * s
    w = wave[:n].reshape(-1, s)
    f = flux[:n].reshape(-1, s)
    e = err[:n].reshape(-1, s)
    wt = 1.0 / e ** 2
    sw = wt.sum(axis=1)
    return w.mean(axis=1), (f * wt).sum(axis=1) / sw, 1.0 / np.sqrt(sw)
