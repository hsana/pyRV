"""Command line: ``pyrv legacy`` (RVmeas8-style options) and ``pyrv run config.yaml``."""
from __future__ import annotations

import argparse
import os
import sys

from .config import FitConfig
from .run import run_fit


def _legacy(a) -> int:
    cfg = FitConfig(
        nstar=2 if a.sb2 else 1,
        use_err=a.err, clean=a.clean or 0.0, xclude=a.xclude, rebin=a.xsmooth, stack=a.bin,
        dlam=a.dlam, vrot=a.vrot, local_cont=a.local_cont,
        tie_width="both" if a.syncro_both else ("per_star" if a.syncro_indiv else "none"),
        tie_ampl="per_star" if a.dilution else "none",
        ftol=a.ftol, legacy=a.legacy, plot=a.ps or a.pdf, noise=a.noise, voigt_param=a.voigt_param, auto_init=a.auto_init, multi_start=a.multi_start,
        clip_sigma=a.clip or 0.0,
    )
    if a.default:
        cfg.use_err, cfg.xclude, cfg.clean, cfg.plot = True, True, 5.0, True
    if a.myobj:
        data_dir = os.path.join(a.base, "DATA", a.myobj)
        setup = os.path.join(data_dir, a.myobj + "_setup.txt")
        lines = os.path.join(data_dir, a.myobj + "_line.lst")
        key = ("_" + a.key) if a.key else ""
        outdir = os.path.join(a.base, a.outroot, a.myobj + key)
        res_name = a.myobj + key + ".res"
    else:
        data_dir, setup, lines = a.data_dir, a.in_f, a.line_list
        outdir, res_name = a.outdir, a.res_f or "result.res"
    if not (setup and lines):
        print("need --myobj or both --in-f and --line-list", file=sys.stderr)
        return 2
    res = run_fit(setup, lines, cfg, data_dir=data_dir, outdir=outdir, res_name=res_name)
    if a.mcmc:
        from .mcmc import sample_rv_posteriors, write_rv_posteriors
        post = sample_rv_posteriors(res, nsteps=a.mcmc)
        write_rv_posteriors(res, post, os.path.join(outdir, res_name + ".rvpost.csv"))
    if a.combofit:
        _export(res, outdir, res_name, dict(instrument=a.combofit, time_reference=a.time_reference,
                                            time_scale=a.time_scale, errors=a.combofit_errors,
                                            target=tuple(a.target) if a.target else None,
                                            time_format=a.time_format))
    from .results import format_report
    print(format_report(res, scaled_errors=not cfg.use_err))
    return 0


def _export(res, outdir, res_name, kw):
    from .results import export_combofit
    base = os.path.join(outdir, res_name)
    snippet = export_combofit(res, base + ".combofit.csv", yaml_file=base + ".combofit.yaml", **kw)
    print("combofit table: %s.combofit.csv\ncombofit config entry (%s.combofit.yaml):\n%s" % (base, base, snippet))


def _run(a) -> int:
    import yaml
    with open(a.config) as fh:
        d = yaml.safe_load(fh)
    inp = d.pop("input")
    cfg = FitConfig.from_dict(d.pop("fit", {}))
    base = os.path.dirname(os.path.abspath(a.config))

    def rel(p):
        return p if (p is None or os.path.isabs(p)) else os.path.join(base, p)

    res = run_fit(rel(inp["setup"]), rel(inp["line_list"]), cfg, data_dir=rel(inp.get("data_dir")),
                  outdir=rel(inp.get("outdir", "results")), res_name=inp.get("res_name", "result.res"))
    out = d.pop("output", {}) or {}
    if out.get("combofit"):
        outdir, res_name = rel(inp.get("outdir", "results")), inp.get("res_name", "result.res")
        _export(res, outdir, res_name, dict(out["combofit"]))
    from .results import format_report
    print(format_report(res, scaled_errors=not cfg.use_err))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pyrv", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    L = sub.add_parser("legacy", help="RVmeas8-style options")
    L.add_argument("--myobj")
    L.add_argument("--base", default=".", help="folder containing DATA/ (with --myobj)")
    L.add_argument("--outroot", default="RES_py")
    L.add_argument("--key", default="")
    L.add_argument("--data-dir"); L.add_argument("--in-f"); L.add_argument("--line-list")
    L.add_argument("--outdir"); L.add_argument("--res-f")
    L.add_argument("--sb1", action="store_true"); L.add_argument("--sb2", action="store_true")
    L.add_argument("--err", action="store_true"); L.add_argument("--xclude", action="store_true")
    L.add_argument("--clean", type=float); L.add_argument("--xsmooth", action="store_true")
    L.add_argument("--bin", action="store_true"); L.add_argument("--dlam", action="store_true")
    L.add_argument("--vrot", action="store_true"); L.add_argument("--local-cont", action="store_true")
    L.add_argument("--syncro-both", action="store_true"); L.add_argument("--syncro-indiv", action="store_true")
    L.add_argument("--dilution", action="store_true"); L.add_argument("--ftol", type=float, default=1e-10)
    L.add_argument("--default", action="store_true"); L.add_argument("--legacy", action="store_true")
    L.add_argument("--noise", choices=["none", "line", "epoch_line"], default="none",
                   help="fit a multiplicative error scale per line or per (epoch,line) window")
    L.add_argument("--auto-init", action="store_true", help="estimate starting RVs from the data")
    L.add_argument("--multi-start", action="store_true", help="fit from setup guesses and automatic ones, keep the best")
    L.add_argument("--clip", type=float, help="reject pixels beyond this many robust sigmas (cosmic rays)")
    L.add_argument("--mcmc", type=int, default=0, metavar="NSTEPS",
                   help="after the fit, sample per-epoch RV posteriors with NSTEPS steps (writes <res>.rvpost.csv)")
    L.add_argument("--voigt-param", choices=["sum_eta", "components"], default="sum_eta")
    L.add_argument("--combofit", metavar="INSTRUMENT",
                   help="also write the RVs as a combofit table (<res>.combofit.csv + .yaml entry) for this instrument label")
    L.add_argument("--time-reference", default="barycentric", choices=["barycentric", "heliocentric"],
                   help="what the epoch times are (HJD = heliocentric, BJD = barycentric), for the combofit entry")
    L.add_argument("--time-scale", default="tdb", help="time scale of the epoch times (tdb, utc, ...), for the combofit entry")
    L.add_argument("--time-format", default=None, help="jd, mjd, rjd ... (default: guessed from the values)")
    L.add_argument("--target", type=float, nargs=2, metavar=("RA_DEG", "DEC_DEG"),
                   help="target coordinates, needed by combofit to convert heliocentric times to BJD_TDB")
    L.add_argument("--combofit-errors", default="scaled", choices=["scaled", "formal"])
    L.add_argument("--ps", action="store_true"); L.add_argument("--pdf", action="store_true")
    L.set_defaults(fn=_legacy)

    R = sub.add_parser("run", help="run from a YAML config")
    R.add_argument("config")
    R.set_defaults(fn=_run)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
