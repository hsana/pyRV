"""Forward model: normalised flux = continuum - sum_stars sign * profile, for every (epoch, line) window.

Structure of the free parameters (names are ``<kind>:<line or epoch>:<star>``, star is 1-based):

    ampl:LINE:s       profile depth (analytic) or depth scale / dilution (vrot mode)
    fwhm:LINE:s       analytic profile width, Angstrom           (not in vrot mode)
    fwhm_l:LINE:s     Lorentzian width of Voigt lines, Angstrom  (V lines only)
    vsini:LINE:s      projected rotational velocity, km/s        (vrot mode)
    rv:EPOCH:s        radial velocity, km/s
    dlam:LINE         wavelength offset of the line w.r.t. the first line, Angstrom   (cfg.dlam)
    cont_off:EPOCH:LINE, cont_slope:EPOCH:LINE   local continuum                      (cfg.local_cont)
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import scipy.sparse as sp

from .config import FitConfig
from .data import Dataset
from .grids import make_profile
from .kernels import broaden
from .params import Parameter, ParameterSet
from .profiles import profile as analytic_profile, profile_grad


def epoch_labels(ds: Dataset) -> List[str]:
    labels, seen = [], {}
    for e in ds.epochs:
        t = e.tag or e.name
        seen[t] = seen.get(t, 0) + 1
        labels.append(t if seen[t] == 1 else "%s#%d" % (t, seen[t]))
    return labels


def _uses_width2(ds: Dataset, cfg: FitConfig, l: int, s: int) -> bool:
    return (not cfg.vrot) and ds.lines[l].kind[s] == "V"


def build_parameters(ds: Dataset, cfg: FitConfig) -> ParameterSet:
    ns, nl = cfg.nstar, ds.nline
    labels = epoch_labels(ds)
    P: List[Parameter] = []

    def first(lst, s, default):
        return default if not lst else lst[min(s, len(lst) - 1)]

    for l, ln in enumerate(ds.lines):
        for s in range(ns):
            n = "%s:%d" % (ln.name, s + 1)
            if cfg.vrot:
                P.append(Parameter("ampl:" + n, first(cfg.init_ampl, s, 1.0), 0.0, 5.0))
                P.append(Parameter("vsini:" + n, first(cfg.init_width, s, 100.0), 10.0, 600.0, unit="km/s"))
            else:
                P.append(Parameter("ampl:" + n, first(cfg.init_ampl, s, 0.15), 0.0, 1.0))
                P.append(Parameter("fwhm:" + n, first(cfg.init_width, s, 1.8), 1e-3, 100.0, unit="A"))
                if _uses_width2(ds, cfg, l, s):
                    if cfg.use_sum_eta:
                        P.append(Parameter("eta:" + n, 0.3, 0.0, 1.0))
                    else:
                        P.append(Parameter("fwhm_l:" + n, first(cfg.init_widthl, s, 1.0), 1e-4, 100.0, unit="A"))
    lo, hi = cfg.rv_bounds
    for e, lab in enumerate(labels):
        for s in range(ns):
            P.append(Parameter("rv:%s:%d" % (lab, s + 1), ds.epochs[e].rv_guess[s], lo, hi, unit="km/s"))
    if cfg.dlam:
        for l in range(1, nl):
            P.append(Parameter("dlam:" + ds.lines[l].name, 0.0, cfg.dlam_bounds[0], cfg.dlam_bounds[1], unit="A"))
    if cfg.local_cont:
        for e, lab in enumerate(labels):
            for l, ln in enumerate(ds.lines):
                if ds.segments[e][l] is not None:
                    P.append(Parameter("cont_off:%s:%s" % (lab, ln.name), 1.0, 0.9, 1.1))
                    P.append(Parameter("cont_slope:%s:%s" % (lab, ln.name), 0.0, -0.1, 0.1))

    # ties ----------------------------------------------------------------------
    byname = {p.name: p for p in P}
    ref = ds.lines[0]
    wname = "vsini" if cfg.vrot else "fwhm"

    if cfg.tie_ampl == "per_star":
        for s in range(ns):
            for l in range(1, nl):
                byname["ampl:%s:%d" % (ds.lines[l].name, s + 1)].tie = "ampl:%s:%d" % (ref.name, s + 1)
    if cfg.tie_width != "none":
        for s in range(ns):
            for l, ln in enumerate(ds.lines):
                p = byname["%s:%s:%d" % (wname, ln.name, s + 1)]
                if cfg.tie_width == "both":
                    master = "%s:%s:1" % (wname, ref.name)
                else:
                    master = "%s:%s:%d" % (wname, ref.name, s + 1)
                if p.name == master:
                    continue
                p.tie = master
                # velocity-consistent tie for analytic widths (corrected mode); legacy ties raw Angstrom
                p.factor = 1.0 if (cfg.vrot or cfg.legacy) else ln.lam0 / ref.lam0

    ps = ParameterSet(P)
    if cfg.overrides:
        ps.apply_overrides(cfg.overrides)
    return ps


class _LineData:
    """Concatenated windows of one line over all epochs that have data."""
    __slots__ = ("l", "W", "F", "S", "E", "epochs", "bounds")

    def __init__(self, l, segs):
        self.l = l
        self.epochs = [e for e, s in segs]
        self.W = np.concatenate([s.wave for _, s in segs])
        self.F = np.concatenate([s.flux for _, s in segs])
        self.S = np.concatenate([s.sig for _, s in segs])
        self.E = np.concatenate([np.full(s.wave.size, e, int) for e, s in segs])
        off = np.cumsum([0] + [s.wave.size for _, s in segs])
        self.bounds = [(e, int(off[k]), int(off[k + 1])) for k, (e, _) in enumerate(segs)]


def _select(ld: "_LineData", keep: np.ndarray):
    """Drop the pixels with keep == False from a line's concatenated arrays (bounds are recomputed)."""
    new_bounds, pos = [], 0
    for e, a, b in ld.bounds:
        n = int(keep[a:b].sum())
        new_bounds.append((e, pos, pos + n))
        pos += n
    ld.W, ld.F, ld.S, ld.E = ld.W[keep], ld.F[keep], ld.S[keep], ld.E[keep]
    ld.bounds = new_bounds


class Model:
    def __init__(self, ds: Dataset, cfg: FitConfig, pset: ParameterSet):
        self.ds, self.cfg, self.pset = ds, cfg, pset
        self.ns = cfg.nstar
        self.c = cfg.c_kms
        self.labels = epoch_labels(ds)
        self.lam0 = np.array([ln.lam0 for ln in ds.lines])
        self.sign = np.array([ln.sign for ln in ds.lines])
        self.lines: List[_LineData] = []
        for l in range(ds.nline):
            segs = [(e, ds.segments[e][l]) for e in range(ds.nspec) if ds.segments[e][l] is not None]
            self.lines.append(_LineData(l, segs))
        self.ndata = sum(ld.W.size for ld in self.lines)
        ix = pset.index
        self.ix_ampl = np.array([[ix["ampl:%s:%d" % (ln.name, s + 1)] for s in range(self.ns)] for ln in ds.lines])
        wname = "vsini" if cfg.vrot else "fwhm"
        self.ix_w = np.array([[ix["%s:%s:%d" % (wname, ln.name, s + 1)] for s in range(self.ns)] for ln in ds.lines])
        self.sum_eta = cfg.use_sum_eta
        w2name = "eta" if self.sum_eta else "fwhm_l"
        self.ix_w2 = [[ix.get("%s:%s:%d" % (w2name, ln.name, s + 1), -1) for s in range(self.ns)] for ln in ds.lines]
        self.ix_rv = np.array([[ix["rv:%s:%d" % (lab, s + 1)] for s in range(self.ns)] for lab in self.labels])
        self.ix_dlam = [-1] + [ix.get("dlam:" + ln.name, -1) for ln in ds.lines[1:]]
        self.ix_cont = {}
        if cfg.local_cont:
            for e, lab in enumerate(self.labels):
                for l, ln in enumerate(ds.lines):
                    k = "cont_off:%s:%s" % (lab, ln.name)
                    if k in ix:
                        self.ix_cont[(e, l)] = (ix[k], ix["cont_slope:%s:%s" % (lab, ln.name)])
        self._templates = None
        if cfg.vrot:
            self._build_templates()

    # ------------------------------------------------------------------
    def _build_templates(self):
        cfg, c = self.cfg, self.c
        self.vgrid, self.base = [], {}
        for l, ln in enumerate(self.ds.lines):
            dev = max(abs(ln.wstart - ln.lam0), abs(ln.wend - ln.lam0)) / ln.lam0 * c
            vmax = dev + max(abs(cfg.rv_bounds[0]), abs(cfg.rv_bounds[1])) + 300.0
            n = int(np.ceil(vmax / cfg.dv_kms))
            v = np.arange(-n, n + 1) * cfg.dv_kms
            self.vgrid.append(v)
            lam = ln.lam0 * (1.0 + v / c)
            for s in range(self.ns):
                if (l, s) not in self.base:
                    prof = self._intrinsic(s)
                    self.base[(l, s)] = prof.depth(lam, ln.lam0)

    def _intrinsic(self, s):
        if not hasattr(self, "_intr"):
            self._intr = {}
        if s not in self._intr:
            self._intr[s] = make_profile(self.cfg, s)
        return self._intr[s]

    def broadened(self, p, l, s):
        """Rotation/instrument-broadened depth template of line l, star s (vrot mode)."""
        return broaden(self.base[(l, s)], self.cfg.dv_kms, p[self.ix_w[l, s]], self.cfg.resolution,
                       self.cfg.limb_darkening, self.c, self.cfg.vmacro_kms)

    # ------------------------------------------------------------------
    def _lam_eff(self, p, l):
        i = self.ix_dlam[l]
        return self.lam0[l] + (p[i] if i >= 0 else 0.0)

    def star_profiles(self, p, ld: _LineData) -> List[np.ndarray]:
        """Positive profile (depth) of each star on the pixels of ``ld`` (sign not applied)."""
        l = ld.l
        lam_eff = self._lam_eff(p, l)
        out = []
        for s in range(self.ns):
            rv = p[self.ix_rv[ld.E, s]]
            wc = (rv / self.c + 1.0) * lam_eff
            ampl = p[self.ix_ampl[l, s]]
            if self.cfg.vrot:
                x = self.c * (ld.W / wc - 1.0)
                out.append(ampl * np.interp(x, self.vgrid[l], self.broadened(p, l, s)))
            else:
                kind = self.ds.lines[l].kind[s]
                w1, w2 = self.widths(p, l, s)
                out.append(ampl * analytic_profile(kind, ld.W - wc, w1, w2, self.cfg.legacy))
        return out

    def widths(self, p, l, s):
        """(w1, w2) in the 'components' convention expected by ``profiles.profile``:
        G/L: (fwhm, None); V: (f_G, f_L) -- converted from (sum width, eta) when that parametrisation is active."""
        w1 = p[self.ix_w[l, s]]
        i2 = self.ix_w2[l][s]
        if i2 < 0:
            return w1, None
        if self.sum_eta:
            eta = p[i2]
            return max((1.0 - eta) * w1, 1e-4), eta * w1
        return w1, p[i2]

    def voigt_widths(self, p, l, s):
        """(f_G, f_L, f_V) in Angstrom for a Voigt line (f_V from the Olivero & Longbothum 1977 approximation)."""
        fg, fl = self.widths(p, l, s)
        return fg, fl, 0.5346 * fl + np.sqrt(0.2166 * fl ** 2 + fg ** 2)

    def continuum(self, p, ld: _LineData):
        if not self.ix_cont:
            return 1.0
        l = ld.l
        c = np.ones_like(ld.W)
        for e, a, b in ld.bounds:
            io, isl = self.ix_cont[(e, l)]
            c[a:b] = p[io] + p[isl] * (ld.W[a:b] - self.lam0[l])
        return c

    def line_model(self, p, ld: _LineData):
        y = self.continuum(p, ld)
        for s, prof in enumerate(self.star_profiles(p, ld)):
            y = y - self.sign[ld.l, s] * prof
        return y

    def residuals_full(self, p) -> np.ndarray:
        return np.concatenate([(ld.F - self.line_model(p, ld)) / ld.S for ld in self.lines])

    def residuals(self, x) -> np.ndarray:
        return self.residuals_full(self.pset.expand(x))

    # ------------------------------------------------------------------
    def clip_outliers(self, p, nsigma: float, side: str = "both", max_frac: float = 0.1, min_keep: int = 8) -> int:
        """Remove pixels whose residual exceeds ``nsigma`` robust sigmas (1.4826*MAD of the window's normalised
        residuals).  At most ``max_frac`` of a window is removed per call.  Removed pixels are kept in
        ``self.clipped`` (dicts) for reporting/plotting.  Returns the number of pixels removed."""
        if not hasattr(self, "clipped"):
            self.clipped = []
        total = 0
        for ld in self.lines:
            r = (ld.F - self.line_model(p, ld)) / ld.S
            keep = np.ones(r.size, bool)
            for e, a, b in ld.bounds:
                rr = r[a:b]
                if rr.size < min_keep + 2:
                    continue
                scale = max(1.4826 * np.median(np.abs(rr - np.median(rr))), 1e-12)
                z = rr / scale
                bad = np.abs(z) > nsigma if side == "both" else (z > nsigma if side == "up" else z < -nsigma)
                nmax = min(int(max_frac * rr.size), rr.size - min_keep)
                if bad.sum() > nmax:                      # keep only the worst ones
                    idx = np.flatnonzero(bad)
                    bad[:] = False
                    bad[idx[np.argsort(-np.abs(z[idx]))[:max(nmax, 0)]]] = True
                for i in np.flatnonzero(bad):
                    self.clipped.append(dict(line=self.ds.lines[ld.l].name, epoch=self.labels[e],
                                             wave=float(ld.W[a + i]), flux=float(ld.F[a + i]),
                                             resid=float(rr[i]), z=float(z[i])))
                keep[a:b] = ~bad
            if not keep.all():
                total += int((~keep).sum())
                _select(ld, keep)
        self.ndata = sum(ld.W.size for ld in self.lines)
        return total

    # ------------------------------------------------------------------
    def rescale_noise(self, p, mode: str, floor=0.2, ceil=20.0):
        """Multiply the sigmas by the rms of the current normalised residuals (per line or per window).

        Maximum-likelihood update of a multiplicative error scale: s^2 = sum(r^2)/n.  Returns the largest
        |ln s| applied (0 means converged).  Cumulative factors are kept in ``self.noise_scale[(line, epoch)]``."""
        if not hasattr(self, "noise_scale"):
            self.noise_scale = {(ld.l, e): 1.0 for ld in self.lines for e, _, _ in ld.bounds}
        worst = 0.0
        for ld in self.lines:
            r2 = ((ld.F - self.line_model(p, ld)) / ld.S) ** 2
            if mode == "line":
                groups = [(None, np.arange(r2.size))]
            else:
                groups = [(e, np.arange(a, b)) for e, a, b in ld.bounds]
            for e, idx in groups:
                f = float(np.clip(np.sqrt(r2[idx].mean()), floor, ceil))
                ld.S[idx] *= f
                worst = max(worst, abs(np.log(f)))
                for ee, a, b in ld.bounds:
                    if e is None or ee == e:
                        self.noise_scale[(ld.l, ee)] *= f
        return worst

    # ------------------------------------------------------------------
    def jacobian(self, x) -> sp.csr_matrix:
        """Analytic Jacobian d(residual)/d(free parameter) as a sparse matrix (rows in line-major pixel order)."""
        ps = self.pset
        p = ps.expand(x)
        fc, rf = ps.free_col, ps.rfac
        rows, cols, vals = [], [], []
        r0 = 0
        c = self.c
        for ld in self.lines:
            l, n = ld.l, ld.W.size
            ridx = r0 + np.arange(n)
            r0 += n
            inv = 1.0 / ld.S

            def add(fi, coef):
                col = fc[fi]
                if np.ndim(col) == 0:
                    if col >= 0:
                        rows.append(ridx)
                        cols.append(np.full(n, col))
                        vals.append(coef * rf[fi])
                else:
                    m = col >= 0
                    rows.append(ridx[m])
                    cols.append(col[m])
                    vals.append((coef * rf[fi])[m])

            lam_eff = self._lam_eff(p, l)
            if self.ix_cont:
                for e, a, b in ld.bounds:
                    io, isl = self.ix_cont[(e, l)]
                    for fi, coef in ((io, np.ones(b - a)), (isl, ld.W[a:b] - self.lam0[l])):
                        col = fc[fi]
                        if col >= 0:
                            rows.append(ridx[a:b])
                            cols.append(np.full(b - a, col))
                            vals.append(-coef * inv[a:b] * rf[fi])
            for s_ in range(self.ns):
                sg = self.sign[l, s_]
                ixr = self.ix_rv[ld.E, s_]
                rv = p[ixr]
                wc = (rv / c + 1.0) * lam_eff
                ampl = p[self.ix_ampl[l, s_]]
                k = sg * inv                       # d r / d P = sign / sigma
                if self.cfg.vrot:
                    xv = c * (ld.W / wc - 1.0)
                    T = self.broadened(p, l, s_)
                    vg = self.vgrid[l]
                    u = np.interp(xv, vg, T)
                    du_dxv = np.interp(xv, vg, np.gradient(T, self.cfg.dv_kms))
                    dP_dwc = ampl * du_dxv * (-c * ld.W / wc ** 2)
                    iw = self.ix_w[l, s_]
                    if fc[iw] >= 0:
                        h = max(0.01 * p[iw], 0.2)
                        pp, pm = p.copy(), p.copy()
                        pp[iw] += h
                        pm[iw] -= h
                        dT = (self.broadened(pp, l, s_) - self.broadened(pm, l, s_)) / (2 * h)
                        add(iw, k * ampl * np.interp(xv, vg, dT))
                else:
                    kind = self.ds.lines[l].kind[s_]
                    w1, w2 = self.widths(p, l, s_)
                    u, du_dx, du_dw1, du_dw2 = profile_grad(kind, ld.W - wc, w1, w2, self.cfg.legacy)
                    dP_dwc = -ampl * du_dx
                    iw, i2 = self.ix_w[l, s_], self.ix_w2[l][s_]
                    if self.sum_eta and i2 >= 0:
                        eta, Wsum = p[i2], p[iw]
                        clamped = (1.0 - eta) * Wsum < 1e-4          # f_G floor active: no sensitivity through f_G
                        dfg_dW, dfg_de = (0.0, 0.0) if clamped else (1.0 - eta, -Wsum)
                        add(iw, k * ampl * (du_dw1 * dfg_dW + du_dw2 * eta))
                        add(i2, k * ampl * (du_dw1 * dfg_de + du_dw2 * Wsum))
                    else:
                        add(iw, k * ampl * du_dw1)
                        if i2 >= 0:
                            add(i2, k * ampl * du_dw2)
                add(self.ix_ampl[l, s_], k * u)
                add(ixr, k * dP_dwc * lam_eff / c)                          # RV
                if self.ix_dlam[l] >= 0:
                    add(self.ix_dlam[l], k * dP_dwc * (rv / c + 1.0))       # line offset
        rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
        return sp.csr_matrix((vals, (rows, cols)), shape=(self.ndata, ps.nfree))

    # ------------------------------------------------------------------
    def sparsity(self) -> sp.csr_matrix:
        """Jacobian sparsity pattern (rows = pixels in line-major order, cols = free parameters)."""
        fc = self.pset.free_col
        rows, cols = [], []
        r0 = 0
        for ld in self.lines:
            l = ld.l
            for e, a, b in ld.bounds:
                dep = []
                for s in range(self.ns):
                    dep += [self.ix_ampl[l, s], self.ix_w[l, s], self.ix_rv[e, s]]
                    if self.ix_w2[l][s] >= 0:
                        dep.append(self.ix_w2[l][s])
                if self.ix_dlam[l] >= 0:
                    dep.append(self.ix_dlam[l])
                if (e, l) in self.ix_cont:
                    dep += list(self.ix_cont[(e, l)])
                c = sorted({int(fc[i]) for i in dep if fc[i] >= 0})
                n = b - a
                rows.append(np.repeat(np.arange(r0, r0 + n), len(c)))
                cols.append(np.tile(c, n))
                r0 += n
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        return sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(self.ndata, self.pset.nfree))

    # ------------------------------------------------------------------
    def equivalent_widths(self, p) -> np.ndarray:
        """EW (Angstrom, positive for both absorption and emission) per (line, star)."""
        from .profiles import equivalent_width, legacy_equivalent_width
        ew = np.zeros((self.ds.nline, self.ns))
        for l, ln in enumerate(self.ds.lines):
            for s in range(self.ns):
                a = p[self.ix_ampl[l, s]]
                if self.cfg.vrot:
                    ew[l, s] = a * self.broadened(p, l, s).sum() * self.cfg.dv_kms * ln.lam0 / self.c
                elif self.cfg.legacy:
                    ew[l, s] = legacy_equivalent_width(a, p[self.ix_w[l, s]])
                else:
                    w1, w2 = self.widths(p, l, s)
                    ew[l, s] = equivalent_width(ln.kind[s], a, w1, w2)
        return ew
