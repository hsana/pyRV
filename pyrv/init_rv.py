"""Automatic starting RVs (SB1 / SB2) from a grid search over template velocities, TODCOR-like.

For each epoch, all line windows are stacked into one depth vector ``y = 1 - flux``.  Each star is represented by a
set of Gaussian absorption (or emission) templates, one per line, of FWHM ``fwhm_kms``.  For every pair of trial
velocities (v1, v2) the two amplitudes are solved analytically (2x2 normal equations, a_i >= 0), so the whole
chi2(v1, v2) surface comes from a few matrix products.  The result is only a *starting point* for the real fit, but it
removes the need for hand-made guesses and the star 1 / star 2 swap that plagues SB2 fits.

Labelling across epochs: star 1 is the one with the stronger lines.  For epochs where the two amplitudes are too
similar to tell, the labelling that lies closer to the (robustly fitted) straight line v2 = alpha + beta * v1 of the
unambiguous epochs is used (valid for any Keplerian SB2: beta = -1/q < 0).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .constants import FWHM_TO_SIGMA


@dataclass
class InitInfo:
    rv: np.ndarray                 # (nspec, nstar)
    amp: np.ndarray                # (nspec, nstar) template amplitudes
    ambiguous: np.ndarray          # (nspec,) bool: labelling decided from the v1-v2 relation
    single: np.ndarray             # (nspec,) bool: only one component detected (v2 set to v1)
    line_fit: Optional[tuple]      # (alpha, beta) of v2 = alpha + beta v1, if determined
    chi2: np.ndarray               # (nspec,) chi2 at the optimum
    chi2_null: np.ndarray          # (nspec,) chi2 of the flat model (y = 0)


def _epoch_pixels(ds, e):
    W, Y, S, L0, LI = [], [], [], [], []
    for l, ln in enumerate(ds.lines):
        seg = ds.segments[e][l]
        if seg is None:
            continue
        W.append(seg.wave)
        Y.append(1.0 - seg.flux)
        S.append(seg.sig)
        L0.append(np.full(seg.wave.size, ln.lam0))
        LI.append(np.full(seg.wave.size, l))
    if not W:
        return None
    return (np.concatenate(W), np.concatenate(Y), np.concatenate(S), np.concatenate(L0), np.concatenate(LI))


def line_widths_kms(ds, c, percentile=10.0):
    """Model-free FWHM (km/s) of every line from the depth moments of its core.

    The per-epoch moment width is inflated by the component separation in SB2 epochs, so a low percentile over epochs
    is used: it picks the epochs where the components are blended, whose width is closest to the intrinsic one."""
    wid = np.full(ds.nline, 150.0)
    for l, ln in enumerate(ds.lines):
        f = []
        for e in range(ds.nspec):
            sg = ds.segments[e][l]
            if sg is None or sg.wave.size < 8:
                continue
            y = 1.0 - sg.flux
            k = max(3, y.size // 7)
            y = np.clip(y - np.median(np.r_[y[:k], y[-k:]]), 0, None)
            y[y < 0.15 * y.max()] = 0
            if y.sum() <= 0:
                continue
            m = np.sum(y * sg.wave) / y.sum()
            var = np.sum(y * (sg.wave - m) ** 2) / y.sum()
            f.append(2.3548 * np.sqrt(var) / ln.lam0 * c)
        if f:
            wid[l] = np.clip(np.percentile(f, percentile), 40.0, 900.0)
    return wid


def estimate_initial_rvs(ds, cfg, fwhm_kms: float = 0.0, dv: float = 3.0, ambiguity: float = 0.25,
                         width_scale: float = 0.7, min_ratio: float = 0.12) -> InitInfo:
    """Starting RVs for every epoch.  ``fwhm_kms`` > 0 forces one template width for all lines; 0 = per-line
    widths from the data (scaled by ``width_scale``).  A second component weaker than ``min_ratio`` times the first,
    or sitting at the edge of the velocity range, is not accepted (the epoch is treated as single/blended)."""
    ns, c = cfg.nstar, cfg.c_kms
    lo, hi = cfg.rv_bounds
    vgrid = np.arange(lo, hi + dv, dv)
    inner = (vgrid > lo + 3 * dv) & (vgrid < hi - 3 * dv)
    sign = np.array([ln.sign for ln in ds.lines])
    lw = np.full(ds.nline, fwhm_kms) if fwhm_kms > 0 else line_widths_kms(ds, c) * width_scale
    rv = np.zeros((ds.nspec, ns))
    amp = np.zeros((ds.nspec, ns))
    chi2 = np.zeros(ds.nspec)
    chi2_null = np.zeros(ds.nspec)
    single = np.zeros(ds.nspec, bool)

    for e in range(ds.nspec):
        px = _epoch_pixels(ds, e)
        if px is None:
            continue
        W, Y, S, L0, LI = px
        w = 1.0 / S ** 2
        starts = np.r_[0, np.flatnonzero(np.diff(LI)) + 1]
        cnt = np.diff(np.r_[starts, W.size])
        w = w * np.repeat(np.mean(cnt) / cnt, cnt)                  # equal weight per window
        sw = np.add.reduceat(w, starts)

        def demean(a):                                               # remove each window's weighted mean
            return a - np.repeat(np.add.reduceat(a * w, starts, axis=-1) / sw, cnt, axis=-1)

        sig_l = L0 * lw[LI] / c * FWHM_TO_SIGMA
        y = demean(Y)
        yy = float(np.sum(w * y ** 2))
        chi2_null[e] = yy
        T = []
        for s in range(ns):
            Ts = np.exp(-0.5 * ((W[None, :] - L0[None, :] * (1.0 + vgrid[:, None] / c)) / sig_l[None, :]) ** 2)
            T.append(demean(Ts * sign[LI, s][None, :]))
        TW = [t * w[None, :] for t in T]
        S11 = np.sum(TW[0] * T[0], axis=1)
        b1 = TW[0] @ y
        r1 = np.where((b1 > 0) & inner, b1 ** 2 / np.maximum(S11, 1e-300), 0.0)
        if ns == 1:
            i = int(np.argmax(r1))
            rv[e, 0], amp[e, 0], chi2[e] = vgrid[i], b1[i] / S11[i], yy - r1[i]
            continue
        S22 = np.sum(TW[1] * T[1], axis=1)
        b2 = TW[1] @ y
        S12 = TW[0] @ T[1].T
        det = S11[:, None] * S22[None, :] - S12 ** 2
        ok = det > 1e-9 * S11[:, None] * S22[None, :]
        detf = np.where(ok, det, 1.0)
        a1 = (b1[:, None] * S22[None, :] - b2[None, :] * S12) / detf
        a2 = (b2[None, :] * S11[:, None] - b1[:, None] * S12) / detf
        red2 = a1 * b1[:, None] + a2 * b2[None, :]
        weak = np.minimum(a1, a2) < min_ratio * np.maximum(a1, a2)
        valid = ok & (a1 > 0) & (a2 > 0) & ~weak & inner[:, None] & inner[None, :]
        r2 = np.where((b2 > 0) & inner, b2 ** 2 / np.maximum(S22, 1e-300), 0.0)
        best2 = np.where(valid, red2, -1e30)
        i2, j2 = np.unravel_index(int(np.argmax(best2)), best2.shape)
        red_pair = best2[i2, j2]
        i1, j1 = int(np.argmax(r1)), int(np.argmax(r2))
        if red_pair > max(r1[i1], r2[j1]) * 1.02 + 1e-12:
            rv[e] = vgrid[i2], vgrid[j2]
            amp[e] = a1[i2, j2], a2[i2, j2]
            chi2[e] = yy - red_pair
        else:
            single[e] = True
            if r1[i1] >= r2[j1]:
                rv[e] = vgrid[i1], vgrid[i1]
                amp[e] = b1[i1] / S11[i1], 0.0
                chi2[e] = yy - r1[i1]
            else:
                rv[e] = vgrid[j1], vgrid[j1]
                amp[e] = 0.0, b2[j1] / S22[j1]
                chi2[e] = yy - r2[j1]

    ambiguous = np.zeros(ds.nspec, bool)
    line_fit = None
    if ns == 2:
        # 1) star 1 = stronger lines
        flip = amp[:, 0] < amp[:, 1]
        rv[flip] = rv[flip][:, ::-1]
        amp[flip] = amp[flip][:, ::-1]
        # 2) ambiguous epochs: compare with the straight line of the clear ones
        ratio = np.abs(np.log((amp[:, 0] + 1e-12) / (amp[:, 1] + 1e-12)))
        clear = (ratio > ambiguity) & ~single & (np.abs(rv[:, 0] - rv[:, 1]) > 30.0)
        ambiguous = ~clear & ~single
        flippable = ~single
        if flippable.sum() >= 3:
            rv, amp, line_fit = _resolve_labels(rv, amp, fixed=clear | single, use=~single)
    return InitInfo(rv, amp, ambiguous, single, line_fit, chi2, chi2_null)


def _resolve_labels(rv, amp, fixed, use=None, nstart=60, seed=0):
    """Choose per-epoch (v1, v2) vs (v2, v1) so that all epochs lie on one straight line v2 = alpha + beta v1
    (any Keplerian SB2 does, with beta = -1/q < 0).  ``fixed`` epochs keep their labelling (clear amplitude ratio).
    Random restarts of an alternating line-fit / re-assignment; the best total |residual| wins.  If no epoch is
    fixed the global labelling is arbitrary -> star 1 is taken to be the one with the larger mean amplitude."""
    rng = np.random.default_rng(seed)
    n = rv.shape[0]
    use = np.ones(n, bool) if use is None else use      # epochs entering the line fit (blended ones do not)
    free = ~fixed & use
    best = None
    for k in range(nstart):
        swap = np.zeros(n, bool)
        swap[free] = rng.random(free.sum()) < 0.5 if k else (amp[free, 0] < amp[free, 1])
        for _ in range(30):
            v = np.where(swap[:, None], rv[:, ::-1], rv)
            al, be = _robust_line(v[use, 0], v[use, 1])
            keep = np.abs(rv[:, 1] - (al + be * rv[:, 0]))
            flip = np.abs(rv[:, 0] - (al + be * rv[:, 1]))        # residual if swapped
            new = np.where(free, flip < keep, swap)
            if np.array_equal(new, swap):
                break
            swap = new
        v = np.where(swap[:, None], rv[:, ::-1], rv)
        al, be = _robust_line(v[use, 0], v[use, 1])
        cost = float(np.sum(np.abs(v[use, 1] - (al + be * v[use, 0])))) + (1e6 if be >= 0 else 0.0)
        if best is None or cost < best[0] - 1e-9:
            best = (cost, swap.copy(), (al, be))
    _, swap, line = best
    rv = np.where(swap[:, None], rv[:, ::-1], rv)
    amp = np.where(swap[:, None], amp[:, ::-1], amp)
    if not fixed.any() and amp[:, 0].sum() < amp[:, 1].sum():      # arbitrary global labelling: stronger = star 1
        rv, amp = rv[:, ::-1], amp[:, ::-1]
        line = (-line[0] / line[1], 1.0 / line[1]) if line[1] else line
    return rv, amp, line


def _robust_line(x, y):
    """Least-absolute-deviation-ish line through (x, y) via iteratively re-weighted least squares."""
    w = np.ones_like(x)
    for _ in range(20):
        A = np.vstack([np.ones_like(x), x]).T * w[:, None]
        coef, *_ = np.linalg.lstsq(A, y * w, rcond=None)
        r = np.abs(y - A[:, 0] / np.maximum(w, 1e-12) * coef[0] - x * coef[1])
        w = 1.0 / np.sqrt(np.maximum(r, 1.0))
    return float(coef[0]), float(coef[1])


def apply_initial_rvs(ds, rv):
    for e, ep in enumerate(ds.epochs):
        for s in range(rv.shape[1]):
            ep.rv_guess[s] = float(rv[e, s])
