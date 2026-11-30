"""Bounded Levenberg-Marquardt on the normal equations (Marquardt diagonal scaling, projected active set).

For problems with ~1e5 residuals and 1e2-1e3 parameters this is far cheaper per iteration than scipy's TRF with
sparse Jacobians (whose LSMR inner solver dominated the run time): only J^T J (n x n) and J^T r are formed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp


@dataclass
class LMResult:
    x: np.ndarray
    fun: np.ndarray
    jac: object
    active_mask: np.ndarray
    nfev: int
    njev: int
    status: int
    message: str
    cost: float            # chi2 = sum(r^2)


def _dense(a):
    return a.toarray() if sp.issparse(a) else np.asarray(a)


def lm_bounded(fun: Callable, jac: Callable, x0, lb, ub, ftol=1e-8, xtol=1e-8, gtol=1e-8,
               max_nfev: Optional[int] = None) -> LMResult:
    n = len(x0)
    max_nfev = max_nfev or 100 * (n + 1)
    x = np.clip(np.asarray(x0, float), lb, ub)
    r = fun(x)
    nfev, njev = 1, 1
    cost = float(r @ r)
    J = jac(x)
    lam, nu = 1e-3, 2.0
    small = 0                                  # consecutive iterations that satisfy the ftol test
    Dmon = np.zeros(n)                         # MINPACK-style: the scaling never decreases
    status, msg = 0, "max_nfev reached"
    while nfev < max_nfev:
        A = _dense(J.T @ J)
        g = np.asarray(J.T @ r).ravel()
        diag = np.diag(A).copy()
        dmax = diag.max() if n else 1.0
        Dmon = np.maximum(Dmon, diag)
        D = np.maximum(Dmon, 1e-12 * max(dmax, 1e-300))
        act = ((x <= lb) & (g > 0)) | ((x >= ub) & (g < 0))
        free = ~act
        rnorm = np.sqrt(cost)
        with np.errstate(divide="ignore", invalid="ignore"):
            cosg = np.where(diag > 0, np.abs(g) / (np.sqrt(diag) * max(rnorm, 1e-300)), 0.0)
        if not free.any() or cosg[free].max() < gtol:
            status, msg = 1, "gtol"
            break
        Aff, gf = A[np.ix_(free, free)], g[free]
        accepted = False
        while nfev < max_nfev:
            M = Aff + lam * np.diag(D[free])
            try:
                df = -np.linalg.solve(M, gf)
            except np.linalg.LinAlgError:
                df = -np.linalg.lstsq(M, gf, rcond=None)[0]
            d = np.zeros(n)
            d[free] = df
            xn = np.clip(x + d, lb, ub)
            step = xn - x
            if not np.any(step):
                status, msg = 3, "xtol (no movement)"
                break
            rn = fun(xn)
            nfev += 1
            costn = float(rn @ rn)
            if not np.isfinite(costn):
                lam *= nu
                nu *= 2.0
                continue
            pred = -(2.0 * g @ step + step @ A @ step)
            gain = cost - costn
            if pred > 0 and gain / pred > 1e-4:
                accepted = True
                break
            lam *= nu
            nu *= 2.0
            if lam > 1e14:
                break
        if status in (3,):
            break
        if not accepted:
            status, msg = (4, "no further decrease (lambda too large)") if lam > 1e14 else (0, "max_nfev reached")
            break
        rho = gain / pred
        x, r, cost = xn, rn, costn
        J = jac(x)
        njev += 1
        lam *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
        nu = 2.0
        if gain < ftol * max(cost, 1e-300) and pred < ftol * max(cost, 1e-300) * 2:
            small += 1
            if small >= 2:                     # one tiny step can just be a damped step in a narrow valley
                status, msg = 2, "ftol"
                break
        else:
            small = 0
        if np.linalg.norm(np.sqrt(D) * step) < xtol * np.linalg.norm(np.sqrt(D) * x):
            status, msg = 3, "xtol"
            break
    A = None
    g = np.asarray(J.T @ r).ravel()
    mask = np.zeros(n, int)
    mask[(x <= lb) & (g > 0)] = -1
    mask[(x >= ub) & (g < 0)] = 1
    return LMResult(x, r, J, mask, nfev, njev, status, msg, cost)
