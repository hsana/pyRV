"""Least-squares engine (scipy TRF with bounds and a sparse Jacobian) and uncertainty estimates."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist

from .lm import lm_bounded
from .model import Model

NEAR_BOUND = 5e-3        # a free parameter within this fraction of its range of a bound is treated as pegged
POORLY = 0.25            # formal error larger than this fraction of the allowed range: 'poorly constrained'


@dataclass
class FitResult:
    model: Model
    x: np.ndarray                 # free-parameter vector at the solution
    p: np.ndarray                 # full parameter vector
    perr: np.ndarray              # formal 1-sigma errors of all parameters (MPFIT-like)
    perr_scaled: np.ndarray       # errors multiplied by sqrt(chi2_red)
    chi2: float
    dof: int
    nfev: int
    status: int
    message: str
    at_bound: np.ndarray          # full-vector bool: pegged at (or within 0.5% of the range of) a bound
    poorly: np.ndarray            # full-vector bool: formal error > 25% of the allowed range
    resid: np.ndarray = field(repr=False, default=None)
    noise_scale: Optional[Dict[Tuple[int, int], float]] = None   # (line, epoch) -> cumulative error scale
    chi2_unscaled: Optional[float] = None                         # chi2 with the original sigmas
    clipped: Optional[list] = None                                # pixels rejected by the outlier clipping
    cov: Optional[np.ndarray] = field(repr=False, default=None)  # (J^T J)^-1 over the free parameters (formal, pegged -> 0)

    @property
    def chi2_red(self):
        return self.chi2 / self.dof if self.dof > 0 else float("nan")

    @property
    def q(self):
        return float(chi2_dist.sf(self.chi2, self.dof)) if self.dof > 0 else float("nan")

    @property
    def rms(self):
        return float(np.sqrt(self.chi2_red))


def _covariance(jac, pegged):
    """Covariance (J^T J)^-1 over the free parameters that are not pegged at a bound."""
    n = jac.shape[1]
    ok = ~pegged
    cov = np.zeros((n, n))
    if ok.sum() == 0:
        return cov
    J = jac.tocsc()[:, np.flatnonzero(ok)] if hasattr(jac, "tocsc") else jac[:, ok]
    jtj = J.T @ J
    jtj = jtj.toarray() if hasattr(jtj, "toarray") else np.asarray(jtj)
    cov[np.ix_(ok, ok)] = np.linalg.pinv(jtj)
    return cov


def _solve(model: Model, x0, verbose):
    cfg, ps = model.cfg, model.pset
    lb, ub = ps.bounds()
    if cfg.solver == "lm" and cfg.loss == "linear":
        return lm_bounded(model.residuals, model.jacobian, x0, lb, ub, cfg.ftol, cfg.xtol, cfg.gtol, cfg.max_nfev)
    return least_squares(model.residuals, x0, bounds=(lb, ub), method="trf", x_scale="jac",
                         jac_sparsity=model.sparsity(), ftol=cfg.ftol, xtol=cfg.xtol, gtol=cfg.gtol,
                         max_nfev=cfg.max_nfev, loss=cfg.loss, f_scale=cfg.f_scale, verbose=verbose)


def fit(model: Model, verbose: int = 0) -> FitResult:
    cfg, ps = model.cfg, model.pset
    x0 = ps.x0()
    lb, ub = ps.bounds()
    if ps.nfree == 0:
        raise ValueError("no free parameters")
    if model.ndata <= ps.nfree:
        raise ValueError("fewer data points (%d) than free parameters (%d)" % (model.ndata, ps.nfree))

    res = _solve(model, x0, verbose)
    nfev = res.nfev
    if cfg.clip_sigma > 0:
        for _ in range(max(cfg.clip_iter, 1)):
            n = model.clip_outliers(ps.expand(res.x), cfg.clip_sigma, cfg.clip_side, cfg.clip_max_frac)
            if n == 0:
                break
            res = _solve(model, res.x, verbose)
            nfev += res.nfev
    chi2_unscaled = float(np.sum(res.fun ** 2))
    if cfg.noise != "none":
        for _ in range(max(cfg.noise_iter, 1)):
            worst = model.rescale_noise(ps.expand(res.x), cfg.noise)
            res = _solve(model, res.x, verbose)
            nfev += res.nfev
            if worst < 0.01:
                break

    p = ps.expand(res.x)
    r = res.fun
    chi2 = float(np.sum(r ** 2))
    if cfg.noise != "none" and getattr(model, "noise_scale", None):
        # chi2 of the final solution with the ORIGINAL sigmas (comparable between different starts)
        chi2_unscaled, pos = 0.0, 0
        for ld in model.lines:
            for e, a, b in ld.bounds:
                chi2_unscaled += float(np.sum(r[pos + a:pos + b] ** 2)) * model.noise_scale[(ld.l, e)] ** 2
            pos += ld.W.size
    dof = model.ndata - ps.nfree

    rng = ub - lb
    pegged = (res.active_mask != 0) | (np.isfinite(rng) & ((res.x - lb < NEAR_BOUND * rng) | (ub - res.x < NEAR_BOUND * rng)))
    cov = _covariance(res.jac, pegged)
    err_free = np.sqrt(np.clip(np.diag(cov), 0, None))
    perr = np.zeros(len(ps.params))
    perr[ps.free_idx] = err_free
    if ps.tied_idx.size:
        perr[ps.tied_idx] = perr[ps.root[ps.tied_idx]] * np.abs(ps.rfac[ps.tied_idx])
    scale = np.sqrt(chi2 / dof) if dof > 0 else 1.0

    at_bound = np.zeros(len(ps.params), bool)
    at_bound[ps.free_idx] = pegged
    poorly = np.zeros(len(ps.params), bool)
    with np.errstate(invalid="ignore"):
        poorly[ps.free_idx] = np.isfinite(rng) & (err_free * scale > POORLY * rng)
    return FitResult(model, res.x, p, perr, perr * scale, chi2, dof, nfev, res.status, res.message,
                     at_bound, poorly, r, getattr(model, "noise_scale", None),
                     chi2_unscaled if cfg.noise != "none" else None, getattr(model, "clipped", None), cov)
