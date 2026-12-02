"""Results: RV table, RV statistics, and the RVmeas-style ``.res`` text report."""
from __future__ import annotations

import os
from typing import List, Optional

import numpy as np
from scipy.stats import chi2 as chi2_dist

from .fit import FitResult
from .profiles import FWHM_TO_SIGMA_LEGACY  # noqa: F401  (re-export for convenience)


def rv_table(res: FitResult):
    """Return (labels, hjd, rv[nspec,ns], err[nspec,ns], err_scaled[nspec,ns])."""
    m = res.model
    ns, n = m.ns, m.ds.nspec
    rv = res.p[m.ix_rv]
    err = res.perr[m.ix_rv]
    errs = res.perr_scaled[m.ix_rv]
    hjd = np.array([e.hjd for e in m.ds.epochs])
    return m.labels, hjd, rv.reshape(n, ns), err.reshape(n, ns), errs.reshape(n, ns)


def rv_stats(rv, err, alpha=1e-4):
    """Weighted mean and variability tests (port of compute_stats)."""
    rv, err = np.asarray(rv, float), np.asarray(err, float)
    ok = err > 0
    if ok.sum() == 0:
        return dict(mu=np.nan, err_mu=np.nan, chi2=np.nan, chi2r=np.nan, p=np.nan, nu=-1, drv=np.nan,
                    stdmax=np.nan, variable=False)
    x, s = rv[ok], err[ok]
    w = 1.0 / s ** 2
    mu = float(np.sum(x * w) / np.sum(w))
    err_mu = float(1.0 / np.sqrt(np.sum(w)))
    omc = (x - mu) / s
    nu = x.size - 1
    c2 = float(np.sum(omc ** 2))
    p = float(chi2_dist.sf(c2, nu)) if nu > 0 else np.nan
    stdmax = float(np.max(np.abs(omc)))
    return dict(mu=mu, err_mu=err_mu, chi2=c2, chi2r=c2 / nu if nu > 0 else np.nan, p=p, nu=nu,
                drv=float(x.max() - x.min()), stdmax=stdmax,
                variable=bool((p < alpha) or stdmax > 4.0))


def _fmt_pm(v, e, w=10, d=4):
    return "%*.*f +/- %*.*f" % (w, d, v, w, d, e)


def format_report(res: FitResult, show_hjd=True, scaled_errors=False) -> str:
    m, cfg, ds = res.model, res.model.cfg, res.model.ds
    ns = m.ns
    err = res.perr_scaled if scaled_errors else res.perr
    p, ix = res.p, m.ix_w
    out: List[str] = []
    for l, ln in enumerate(ds.lines):
        out.append("---------- %s ----------" % ln.name)
        ew = m.equivalent_widths(p)
        def row(label, vals, errs, fmt="%10.4f", idx=None):
            cells = []
            for k, (v, e) in enumerate(zip(vals, errs)):
                peg = idx is not None and idx[k] >= 0 and res.at_bound[idx[k]]
                cells.append("%s +/- %s" % (fmt % v, ("%10s" % "(pegged)") if peg else (fmt % e)))
            return "%-10s" % label + "  ".join(cells)
        stars = range(ns)
        out.append(row("AMPL:", [p[m.ix_ampl[l, s]] for s in stars], [err[m.ix_ampl[l, s]] for s in stars],
                       idx=[m.ix_ampl[l, s] for s in stars]))
        if cfg.vrot:
            out.append(row("VSINI:", [p[ix[l, s]] for s in stars], [err[ix[l, s]] for s in stars]))
        else:
            k = FWHM_TO_SIGMA_LEGACY if cfg.legacy else 1 / 2.35482
            has_v = any(m.ix_w2[l][s] >= 0 for s in stars)
            if m.sum_eta and has_v:
                out.append(row("FWHM_SUM:", [p[ix[l, s]] for s in stars], [err[ix[l, s]] for s in stars],
                               idx=[ix[l, s] for s in stars]))
                out.append(row("ETA:", [p[m.ix_w2[l][s]] if m.ix_w2[l][s] >= 0 else 0.0 for s in stars],
                               [err[m.ix_w2[l][s]] if m.ix_w2[l][s] >= 0 else 0.0 for s in stars], "%10.4f",
                               idx=[m.ix_w2[l][s] for s in stars]))
                for s in stars:
                    if m.ix_w2[l][s] >= 0:
                        fg, fl, fv = m.voigt_widths(p, l, s)
                        out.append("          star %d: FWHM_G=%.4f  FWHM_L=%.4f  FWHM_V=%.4f A" % (s + 1, fg, fl, fv))
            else:
                out.append(row("FWHM:", [p[ix[l, s]] for s in stars], [err[ix[l, s]] for s in stars],
                               idx=[ix[l, s] for s in stars]))
                if has_v:
                    nm = "VOIGT_GAM:" if cfg.legacy else "FWHM_L:"
                    out.append(row(nm, [p[m.ix_w2[l][s]] if m.ix_w2[l][s] >= 0 else 0.0 for s in stars],
                                   [err[m.ix_w2[l][s]] if m.ix_w2[l][s] >= 0 else 0.0 for s in stars], "%10.5f",
                                   idx=[m.ix_w2[l][s] for s in stars]))
                out.append(row("SIGMA:", [p[ix[l, s]] * k for s in stars], [err[ix[l, s]] * k for s in stars]))
        a_rel = [err[m.ix_ampl[l, s]] / p[m.ix_ampl[l, s]] if p[m.ix_ampl[l, s]] else 0.0 for s in stars]
        w_rel = [err[ix[l, s]] / p[ix[l, s]] if p[ix[l, s]] else 0.0 for s in stars]
        out.append(row("EW:", [ew[l, s] for s in stars],
                       [ew[l, s] * np.hypot(a_rel[s], w_rel[s]) for s in stars]))
    out.append("------------ RV ------------")
    labels, hjd, rv, e_rv, e_rvs = rv_table(res)
    e_use = e_rvs if scaled_errors else e_rv
    for i, lab in enumerate(labels):
        head = "RV%d: %s:  " % (i + 1, ds.epochs[i].name)
        cells = "  ".join("%10.4f +/- %10.4f" % (rv[i, s], e_use[i, s]) for s in range(ns))
        out.append("%-45s%s%s" % (head, ("%10.4f  " % hjd[i]) if show_hjd else "", cells))
    if cfg.dlam:
        out.append("---------- Dlambda --------")
        for l in range(1, ds.nline):
            i = m.ix_dlam[l]
            ln = ds.lines[l]
            out.append("Dlam%d: %s:  %10.4f +/- %10.4f --> %10.4f  (%10.4f +/- %10.4f km/s)" % (
                l + 1, ln.name, p[i], err[i], p[i] + ln.lam0, p[i] / ln.lam0 * m.c, err[i] / ln.lam0 * m.c))
    out.append("------------ QC ------------")
    out.append("CHISQR (dof): %14.3f (dof= %d)" % (res.chi2, res.dof))
    out.append("Fitted par: %d" % res.model.pset.nfree)
    out.append("CHI2RED: %12.7f  Q= %12.7f" % (res.chi2_red, res.q))
    out.append("RMS: %12.7f" % res.rms)
    out.append("ERRORS: %s" % ("scaled by sqrt(chi2_red)" if scaled_errors else "formal (unscaled)"))
    if res.chi2_unscaled is not None:
        out.append("NOISE MODEL: %s (chi2 with the original sigmas: %.1f)" % (cfg.noise, res.chi2_unscaled))
        if res.noise_scale:
            f = np.array(list(res.noise_scale.values()))
            out.append("  error-scale factors: median %.2f, range %.2f-%.2f" % (np.median(f), f.min(), f.max()))
    if res.clipped is not None:
        n = len(res.clipped)
        tot = res.model.ndata + n
        out.append("OUTLIER CLIPPING: %d pixels rejected (%.2f%% of %d) at %.1f robust sigma, side=%s" % (
            n, 100.0 * n / max(tot, 1), tot, cfg.clip_sigma, cfg.clip_side))
        if n:
            from collections import Counter
            top = Counter(c["line"] for c in res.clipped).most_common(4)
            out.append("  most affected lines: " + ", ".join("%s (%d)" % t for t in top))
    nb = [res.model.pset.params[i].name for i in np.flatnonzero(res.at_bound)]
    if nb:
        out.append("WARNING: parameters pegged at a bound (errors excluded from the covariance): " + ", ".join(nb))
    npr = [res.model.pset.params[i].name for i in np.flatnonzero(res.poorly)]
    if npr:
        out.append("WARNING: poorly constrained parameters (error > 25%% of the allowed range): " + ", ".join(npr))
    out.append("----------- STATS ----------")
    for s in range(ns):
        st = rv_stats(rv[:, s], e_use[:, s])
        out.append("     RV%dmean: %7.2f +/- %5.2f     Chi2red: %8.2e (nu=%4d)" % (
            s + 1, st["mu"], st["err_mu"], st["chi2r"], st["nu"]))
        out.append("1-P(chi2,nu): %8.2E%s" % (st["p"], " --> VARIABLE" if st["variable"] else ""))
        out.append("   max(dRV%d) : %7.2f      max(dSIGMA) : %7.2f" % (s + 1, st["drv"], st["stdmax"]))
    return "\n".join(out) + "\n"


def write_params(res: FitResult, filename: str):
    """Full parameter table (CSV): value, formal and scaled errors, bound/constraint flags."""
    ps = res.model.pset
    with open(filename, "w") as fh:
        fh.write("name,value,err,err_scaled,unit,free,tied_to,pegged,poorly_constrained\n")
        for i, q in enumerate(ps.params):
            fh.write("%s,%.8g,%.6g,%.6g,%s,%d,%s,%d,%d\n" % (
                q.name, res.p[i], res.perr[i], res.perr_scaled[i], q.unit, int(i in set(ps.free_idx.tolist())),
                q.tie or "", int(res.at_bound[i]), int(res.poorly[i])))
    if res.noise_scale:
        with open(filename.replace(".params.csv", ".noise.csv"), "w") as fh:
            fh.write("line,epoch,error_scale\n")
            m = res.model
            for (l, e), f in sorted(res.noise_scale.items()):
                fh.write("%s,%s,%.4f\n" % (m.ds.lines[l].name, m.labels[e], f))


def write_outputs(res: FitResult, res_file: str, scaled_errors: Optional[bool] = None):
    """Write ``<res_file>`` (text report) and ``<res_file>.rv.csv`` (RV table)."""
    cfg = res.model.cfg
    if scaled_errors is None:
        scaled_errors = not cfg.use_err          # sigma = 1 -> formal errors are meaningless
    os.makedirs(os.path.dirname(os.path.abspath(res_file)), exist_ok=True)
    with open(res_file, "w") as fh:
        fh.write(format_report(res, scaled_errors=scaled_errors))
    write_params(res, res_file + ".params.csv")
    if res.clipped:
        with open(res_file + ".clipped.csv", "w") as fh:
            fh.write("line,epoch,wavelength,flux,resid_sigma,robust_z\n")
            for c in res.clipped:
                fh.write("%s,%s,%.5f,%.5f,%.3f,%.2f\n" % (c["line"], c["epoch"], c["wave"], c["flux"], c["resid"], c["z"]))
    labels, hjd, rv, e, es = rv_table(res)
    with open(res_file + ".rv.csv", "w") as fh:
        hdr = ["epoch", "hjd"]
        for s in range(res.model.ns):
            hdr += ["rv%d" % (s + 1), "rv%d_err" % (s + 1), "rv%d_err_scaled" % (s + 1)]
        fh.write(",".join(hdr) + "\n")
        for i, lab in enumerate(labels):
            row = [lab, "%.6f" % hjd[i]]
            for s in range(res.model.ns):
                row += ["%.5f" % rv[i, s], "%.5f" % e[i, s], "%.5f" % es[i, s]]
            fh.write(",".join(row) + "\n")


def rv_covariance(res: FitResult):
    """Covariance (km^2/s^2) between the RVs of star 1 and star 2 at each epoch, scaled like ``perr_scaled``
    (times chi2_red).  NaN where it is not defined (SB1, tied or pegged RVs).  Primary and secondary velocities
    fitted from the same spectrum are correlated, in blends strongly and negatively."""
    m, ps = res.model, res.model.pset
    out = np.full(m.ds.nspec, np.nan)
    if m.ns != 2 or res.cov is None:
        return out
    scale2 = res.chi2 / res.dof if res.dof > 0 else 1.0
    for e in range(m.ds.nspec):
        i1, i2 = m.ix_rv[e, 0], m.ix_rv[e, 1]
        c1, c2 = ps.free_col[i1], ps.free_col[i2]
        if c1 >= 0 and c2 >= 0 and ps.root[i1] == i1 and ps.root[i2] == i2:
            out[e] = res.cov[c1, c2] * scale2
    return out


def export_combofit(res: FitResult, csv_file: str, instrument: str = "SPEC", errors: str = "scaled",
                    time_reference: str = "barycentric", time_scale: str = "tdb", orbit: str = "AB",
                    yaml_file: Optional[str] = None, target=None, time_format: Optional[str] = None):
    """Write the RVs as a combofit ``kind: pairs`` table (one row per epoch) and, optionally, the matching YAML
    ``data:`` entry.  ``errors`` = 'scaled' (formal x sqrt(chi2_red), the honest choice) or 'formal'.  ``cov12`` is the
    error covariance of the two stars' RVs of one spectrum (same scaling).  The time column is the epoch time as
    read by pyrv: say in ``time_reference`` what it is ('barycentric' = BJD, 'heliocentric' = HJD; combofit then
    needs the target coordinates, ``target=(ra_deg, dec_deg)``) and in ``time_scale`` its scale ('tdb', 'utc', ...); ``time_format`` is any combofit format
    ('jd', 'mjd', 'rjd', ...), guessed when None."""
    if errors not in ("scaled", "formal"):
        raise ValueError("errors must be 'scaled' or 'formal'")
    labels, hjd, rv, e, es = rv_table(res)
    guessed = time_format is None
    if guessed:             # 'jd' for full Julian dates, else 'mjd' (a reduced JD differs by 0.5 d: pass 'rjd' yourself)
        time_format = "jd" if np.nanmedian(hjd) > 2.0e6 else "mjd"
    err = es if errors == "scaled" else e
    ns = res.model.ns
    cov12 = rv_covariance(res)
    if errors == "formal" and np.isfinite(cov12).any():
        cov12 = cov12 / (res.chi2 / res.dof if res.dof > 0 else 1.0)
    os.makedirs(os.path.dirname(os.path.abspath(csv_file)), exist_ok=True)
    with open(csv_file, "w") as fh:
        fh.write("t,rv1,err1,rv2,err2,cov12,epoch\n")
        for i in range(len(labels)):
            r2 = ("%.5f" % rv[i, 1]) if ns == 2 else "nan"
            e2 = ("%.5f" % err[i, 1]) if ns == 2 else "nan"
            c = ("%.6g" % cov12[i]) if np.isfinite(cov12[i]) else ""
            fh.write("%.6f,%.5f,%.5f,%s,%s,%s,%s\n" % (hjd[i], rv[i, 0], err[i, 0], r2, e2, c, labels[i]))
    time_blk = "{format: %s, scale: %s, reference: %s%s}" % (
        time_format, time_scale, time_reference, "" if target is None or time_reference == "barycentric"
        else ", target: [%.6f, %.6f]" % tuple(target))
    snippet = (
        "  - type: rv\n"
        "    kind: pairs\n"
        "    file: %s\n"
        "    instrument: %s\n"
        "    orbit: %s\n"
        "    columns: {t: t, rv1: rv1, err1: err1, rv2: rv2, err2: err2, cov12: cov12}\n"
        "    time: %s\n"
        "    jitter: true\n" % (os.path.basename(csv_file), instrument, orbit, time_blk))
    if time_reference != "barycentric" and target is None:
        snippet = snippet.replace("    time: %s\n" % time_blk,
                                  "    time: %s   # EDIT: add  target: [RA_deg, DEC_deg]  inside the braces\n" % time_blk)
    if guessed:
        snippet = snippet.replace("    jitter: true\n", "    jitter: true\n    # time format '%s' was guessed from the values (jd if > 2e6, else mjd): check it\n" % time_format)
    if yaml_file:
        with open(yaml_file, "w") as fh:
            fh.write("# paste under 'data:' in the combofit configuration\n" + snippet)
    return snippet
