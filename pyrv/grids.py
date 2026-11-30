"""Intrinsic (non-rotating) line profiles for ``vrot`` mode.

* ``PlaceholderProfile``: Gaussian of fixed velocity width (RVmeas8's spt='NULL').
* ``TlustyGrid``: normalised TLUSTY spectra (``<name>.vis.7`` / continuum ``<name>.vis.17``),
  bilinear interpolation in (Teff, log g).

Every profile returns the *line depth* ``1 - F/Fc`` on a wavelength array given in AIR wavelengths
(the medium of the usual line lists), converting from vacuum when needed.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from functools import lru_cache

import numpy as np

from .constants import C_KMS


def vacuum_to_air(lam_vac):
    """IAU / Morton (1991) vacuum -> air conversion (Angstrom)."""
    lam_vac = np.asarray(lam_vac, dtype=float)
    s2 = (1e4 / lam_vac) ** 2
    n = 1.0 + 8.336624212083e-5 + 2.408926869968e-2 / (130.1065924522 - s2) \
        + 1.599740894897e-4 / (38.92568793293 - s2)
    return lam_vac / n


def air_to_vacuum(lam_air):
    """Inverse of :func:`vacuum_to_air` (Newton iteration, converges in 2-3 steps)."""
    lam_air = np.asarray(lam_air, dtype=float)
    lam = lam_air.copy()
    for _ in range(4):
        lam = lam + (lam_air - vacuum_to_air(lam))
    return lam


class PlaceholderProfile:
    """Gaussian depth profile of standard deviation ``sigma_kms`` (peak depth 1)."""

    def __init__(self, sigma_kms=5.0, c_kms=C_KMS):
        self.sigma_kms = sigma_kms
        self.c = c_kms

    def depth(self, lam, lam0):
        v = self.c * (np.asarray(lam) / lam0 - 1.0)
        return np.exp(-0.5 * (v / self.sigma_kms) ** 2)


_NAME = re.compile(r"^(?P<pre>[A-Za-z]*)(?P<teff>\d+)g(?P<logg>\d+)v(?P<vt>\d+)\.vis\.7$")


@lru_cache(maxsize=64)
def _load_pair(path7):
    path17 = path7[:-1] + "17"
    a = np.loadtxt(path7)
    b = np.loadtxt(path17)
    return a[:, 0], a[:, 1], b[:, 0], b[:, 1]


class TlustyGrid:
    def __init__(self, directory, teff, logg, vt=None, medium="air"):
        self.dir = os.path.expanduser(directory)
        self.teff, self.logg, self.medium = float(teff), float(logg), medium
        nodes = defaultdict(dict)       # vt -> {(teff, logg): path}
        for fn in os.listdir(self.dir):
            m = _NAME.match(fn)
            if m and os.path.exists(os.path.join(self.dir, fn[:-1] + "17")):
                nodes[int(m["vt"])][(int(m["teff"]), int(m["logg"]) / 100.0)] = os.path.join(self.dir, fn)
        if not nodes:
            raise FileNotFoundError("no TLUSTY '*.vis.7'/'*.vis.17' pairs in %s" % self.dir)
        if vt is None:
            vt = max(nodes, key=lambda k: len(nodes[k]))
        if vt not in nodes:
            raise ValueError("microturbulence tag v%s not in grid (available: %s)" % (vt, sorted(nodes)))
        self.nodes = nodes[vt]
        self.teffs = sorted({t for t, _ in self.nodes})
        self._weights = self._interp_weights()

    def _bracket(self, values, x):
        values = sorted(values)
        x = min(max(x, values[0]), values[-1])
        i = int(np.searchsorted(values, x, side="right")) - 1
        i = min(max(i, 0), len(values) - 2) if len(values) > 1 else 0
        if len(values) == 1:
            return [(values[0], 1.0)]
        lo, hi = values[i], values[i + 1]
        w = (x - lo) / (hi - lo)
        return [(lo, 1.0 - w), (hi, w)]

    def _interp_weights(self):
        out = []
        for t, wt in self._bracket(self.teffs, self.teff):
            loggs = [g for (tt, g) in self.nodes if tt == t]
            for g, wg in self._bracket(loggs, self.logg):
                if wt * wg > 0:
                    out.append((self.nodes[(t, g)], wt * wg))
        return out

    def depth(self, lam, lam0=None):
        lam = np.asarray(lam, dtype=float)
        lam_grid_query = air_to_vacuum(lam) if self.medium == "vacuum" else lam
        total = np.zeros_like(lam)
        for path, w in self._weights:
            wl, fl, wc, fc = _load_pair(path)
            cont = np.interp(lam_grid_query, wc, fc)
            total += w * (1.0 - np.interp(lam_grid_query, wl, fl) / cont)
        return total


def make_profile(cfg, star):
    """Intrinsic profile object for ``star`` (0-based)."""
    ic = cfg.intrinsic
    if ic.kind == "placeholder":
        return PlaceholderProfile(ic.placeholder_kms, cfg.c_kms)
    return TlustyGrid(ic.grid_dir, ic.teff[star], ic.logg[star], vt=ic.vt, medium=ic.medium)
