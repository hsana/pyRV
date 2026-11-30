"""High-level entry point: read inputs, build model, fit, write outputs."""
from __future__ import annotations

import os
from typing import Optional

from .config import FitConfig
from .data import build_dataset
from .fit import FitResult, fit
from .model import Model, build_parameters
from .results import format_report, write_outputs


def run_fit(setup_file: str, line_file: str, cfg: FitConfig, data_dir: Optional[str] = None,
            outdir: Optional[str] = None, res_name: Optional[str] = None, verbose: int = 1) -> FitResult:
    cfg.validate()
    ds = build_dataset(setup_file, line_file, cfg, data_dir)
    if verbose:
        print("Data:", ds.summary())
    starts = [("setup guesses", None)]
    if cfg.auto_init or cfg.multi_start:
        from .init_rv import estimate_initial_rvs
        info = estimate_initial_rvs(ds, cfg, fwhm_kms=cfg.init_fwhm_kms)
        if verbose:
            print("Auto-init RVs: %d epochs (%d ambiguous labelling, %d single-component)" % (
                ds.nspec, int(info.ambiguous.sum()), int(info.single.sum())))
        starts = [("auto-init", info.rv)] if not cfg.multi_start else starts + [("auto-init", info.rv)]
    guesses = [list(e.rv_guess) for e in ds.epochs]
    best = None
    for label, rv0 in starts:
        for e, g in zip(ds.epochs, guesses):
            e.rv_guess = list(g)
        if rv0 is not None:
            from .init_rv import apply_initial_rvs
            apply_initial_rvs(ds, rv0)
        pset = build_parameters(ds, cfg)
        model = Model(ds, cfg, pset)
        if verbose:
            print("Parameters: %d total, %d free" % (len(pset.params), pset.nfree))
        r = fit(model, verbose=max(verbose - 1, 0))
        if verbose:
            print("Fit [%s]: status=%d nfev=%d chi2=%.1f chi2_red=%.4f" % (label, r.status, r.nfev, r.chi2, r.chi2_red))
        score = r.chi2_unscaled if r.chi2_unscaled is not None else r.chi2
        if verbose and r.chi2_unscaled is not None:
            print("  chi2 with the original sigmas: %.1f" % score)
        if best is None or score < best[0]:
            best = (score, r, label)
    res = best[1]
    if verbose and len(starts) > 1:
        print("Best start: %s" % best[2])
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        write_outputs(res, os.path.join(outdir, res_name or "result.res"))
        if cfg.plot:
            from .plotting import plot_fit
            plot_fit(res, outdir)
    return res
