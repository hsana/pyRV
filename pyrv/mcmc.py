"""Posterior sampling with an affine-invariant ensemble sampler (Goodman & Weare 2010 stretch move).

No external dependency.  Two entry points:

* :func:`sample_rv_posteriors` -- the physically interesting one: for every epoch, the posterior of its RV(s) with all
  profile parameters fixed at the best fit (conditional posterior; cheap because only that epoch's pixels are
  evaluated).  Captures non-Gaussian / multimodal SB2 posteriors that the covariance matrix hides.
* :func:`sample_posterior` -- any subset of the free parameters (glob patterns), the rest fixed at the best fit.

Likelihood: ``-chi2/2`` with the sigmas of the fit (so use ``noise='epoch_line'`` for calibrated posteriors);
priors: uniform within the parameter bounds.
"""
from __future__ import annotations

import copy
import fnmatch
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from .fit import FitResult


def stretch_sampler(logp: Callable, x0: np.ndarray, nsteps: int, a: float = 2.0, rng=None):
    """Ensemble sampler.  ``x0`` has shape (nwalkers, ndim), nwalkers even and >= 2*ndim.
    Returns (chain[nsteps, nwalkers, ndim], logp[nsteps, nwalkers], acceptance fraction)."""
    rng = np.random.default_rng(rng)
    nw, nd = x0.shape
    if nw % 2:
        raise ValueError("nwalkers must be even")
    x = x0.copy()
    lp = np.array([logp(xi) for xi in x])
    chain = np.empty((nsteps, nw, nd))
    lps = np.empty((nsteps, nw))
    acc = 0
    half = nw // 2
    for t in range(nsteps):
        for first in (slice(0, half), slice(half, nw)):
            other = x[slice(half, nw)] if first.start == 0 else x[slice(0, half)]
            idx = np.arange(first.start, first.stop)
            zz = ((a - 1.0) * rng.random(idx.size) + 1.0) ** 2 / a
            partner = other[rng.integers(0, other.shape[0], idx.size)]
            prop = partner + zz[:, None] * (x[idx] - partner)
            lpn = np.array([logp(p) for p in prop])
            with np.errstate(invalid="ignore"):
                q = (nd - 1) * np.log(zz) + lpn - lp[idx]
            ok = np.log(rng.random(idx.size)) < q
            ok &= np.isfinite(lpn)
            x[idx[ok]] = prop[ok]
            lp[idx[ok]] = lpn[ok]
            acc += int(ok.sum())
        chain[t], lps[t] = x, lp
    return chain, lps, acc / (nsteps * nw)


def autocorr_time(chain: np.ndarray, c: float = 5.0) -> np.ndarray:
    """Integrated autocorrelation time per dimension (mean over walkers, Sokal windowing)."""
    n, nw, nd = chain.shape
    tau = np.zeros(nd)
    for d in range(nd):
        x = chain[:, :, d] - chain[:, :, d].mean(axis=0)
        f = np.fft.rfft(x, n=2 * n, axis=0)
        acf = np.fft.irfft(f * np.conj(f), axis=0)[:n].mean(axis=1)
        acf /= acf[0] if acf[0] > 0 else 1.0
        taus = 2.0 * np.cumsum(acf) - 1.0
        m = np.arange(n) < c * taus
        k = int(np.argmin(m)) if not m.all() else n - 1
        tau[d] = taus[k]
    return tau


@dataclass
class Posterior:
    names: List[str]
    samples: np.ndarray               # (nsamples, ndim) after burn-in, walkers flattened
    median: np.ndarray
    lo: np.ndarray                    # 16th percentile
    hi: np.ndarray                    # 84th percentile
    mean: np.ndarray
    std: np.ndarray
    acceptance: float
    tau: np.ndarray
    ess: np.ndarray                   # effective sample size


def _summarise(names, chain, acc, burn):
    n0 = int(burn * chain.shape[0])
    flat = chain[n0:].reshape(-1, chain.shape[2])
    tau = autocorr_time(chain[n0:]) if chain.shape[0] - n0 > 20 else np.full(chain.shape[2], np.nan)
    ess = flat.shape[0] / np.maximum(tau, 1.0)
    return Posterior(list(names), flat, np.median(flat, 0), np.percentile(flat, 16, 0), np.percentile(flat, 84, 0),
                     flat.mean(0), flat.std(0), acc, tau, ess)


def _ball(x0, lb, ub, scale, nw, rng):
    """Walkers in a small ball around x0, kept inside the bounds."""
    p = x0 + scale * rng.standard_normal((nw, x0.size))
    return np.clip(p, lb + 1e-9 * (ub - lb), ub - 1e-9 * (ub - lb))


def _epoch_model(model, e):
    """Shallow copy of ``model`` restricted to the pixels of epoch ``e``."""
    from .model import _LineData
    m = copy.copy(model)
    lines = []
    for ld in model.lines:
        for ee, a, b in ld.bounds:
            if ee == e:
                sub = _LineData.__new__(_LineData)
                sub.l, sub.epochs = ld.l, [e]
                sub.W, sub.F, sub.S, sub.E = ld.W[a:b], ld.F[a:b], ld.S[a:b], ld.E[a:b]
                sub.bounds = [(e, 0, b - a)]
                lines.append(sub)
    m.lines = lines
    return m


def sample_rv_posteriors(res: FitResult, nsteps: int = 1500, burn: float = 0.3, nwalkers: Optional[int] = None,
                         seed: int = 0, step_scale: Optional[float] = None) -> Dict[int, Posterior]:
    """Per-epoch conditional posterior of the RV(s); profile parameters fixed at their best-fit values."""
    model, ps, p = res.model, res.model.pset, res.p.copy()
    ns = model.ns
    rng = np.random.default_rng(seed)
    out: Dict[int, Posterior] = {}
    for e in range(model.ds.nspec):
        sub = _epoch_model(model, e)
        if not sub.lines:
            continue
        ix = [model.ix_rv[e, s] for s in range(ns)]
        # tied RVs (rare) would need their masters; sample only free ones
        ix = [i for i in ix if ps.free_col[i] >= 0 and ps.root[i] == i]
        if not ix:
            continue
        lb, ub = ps.lower[ix], ps.upper[ix]
        scale = np.maximum(res.perr_scaled[ix], 1e-3) if step_scale is None else np.full(len(ix), step_scale)

        def logp(x, sub=sub, ix=ix, lb=lb, ub=ub):
            if np.any(x < lb) or np.any(x > ub):
                return -np.inf
            q = p.copy()
            q[ix] = x
            r = sub.residuals_full(q)
            return -0.5 * float(r @ r)

        nw = nwalkers or max(2 * len(ix) + 2, 8)
        nw += nw % 2
        x0 = _ball(p[ix], lb, ub, scale, nw, rng)
        chain, _, acc = stretch_sampler(logp, x0, nsteps, rng=rng)
        out[e] = _summarise(["rv:%s:%d" % (model.labels[e], s + 1) for s in range(len(ix))], chain, acc, burn)
    return out


def sample_posterior(res: FitResult, patterns: List[str], nsteps: int = 2000, burn: float = 0.3,
                     nwalkers: Optional[int] = None, seed: int = 0) -> Posterior:
    """Joint posterior of the free parameters matching ``patterns``; everything else fixed at the best fit.
    Cost is nsteps * nwalkers full-model evaluations -- choose the subset accordingly."""
    model, ps = res.model, res.model.pset
    sel = [i for i in ps.free_idx if any(fnmatch.fnmatchcase(ps.params[i].name, pat) for pat in patterns)]
    if not sel:
        raise ValueError("no free parameter matches %r" % (patterns,))
    rng = np.random.default_rng(seed)
    lb, ub = ps.lower[sel], ps.upper[sel]
    p0 = res.p.copy()
    col = {int(i): k for k, i in enumerate(ps.free_idx)}
    scale = np.maximum(res.perr_scaled[sel], 1e-6 * np.maximum(np.abs(p0[sel]), 1e-3))
    xfree = res.x.copy()

    def logp(x):
        if np.any(x < lb) or np.any(x > ub):
            return -np.inf
        xf = xfree.copy()
        for k, i in enumerate(sel):
            xf[col[int(i)]] = x[k]
        r = model.residuals(xf)
        return -0.5 * float(r @ r)

    nw = nwalkers or max(2 * len(sel) + 2, 16)
    nw += nw % 2
    x0 = _ball(p0[sel], lb, ub, scale, nw, rng)
    chain, _, acc = stretch_sampler(logp, x0, nsteps, rng=rng)
    return _summarise([ps.params[i].name for i in sel], chain, acc, burn)


def write_rv_posteriors(res: FitResult, post: Dict[int, Posterior], filename: str):
    """CSV: median, 16/84 percentiles, std, and the formal (scaled) error for comparison."""
    model = res.model
    with open(filename, "w") as fh:
        fh.write("parameter,best_fit,median,p16,p84,std,formal_err_scaled,tau,ess,acceptance\n")
        for e, po in post.items():
            for k, name in enumerate(po.names):
                i = model.pset.index[name]
                fh.write("%s,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.1f,%.0f,%.2f\n" % (
                    name, res.p[i], po.median[k], po.lo[k], po.hi[k], po.std[k], res.perr_scaled[i],
                    po.tau[k], po.ess[k], po.acceptance))
