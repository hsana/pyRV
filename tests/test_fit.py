import numpy as np
import pytest

from pyrv import FitConfig, run_fit
from pyrv.data import build_dataset
from pyrv.fit import fit
from pyrv.model import Model, build_parameters
from pyrv.results import rv_table


def _fit(synth, **kw):
    cfg = FitConfig(nstar=kw.pop("nstar", 2), plot=False, **kw)
    return run_fit(synth["setup"], synth["lines"], cfg, data_dir=str(synth["dir"]), verbose=0), cfg


def test_sb2_recovers_rvs(synth):
    res, _ = _fit(synth)
    _, _, rv, err, _ = rv_table(res)
    pull = (rv - synth["rv"]) / err
    assert np.all(np.abs(pull) < 5), pull
    assert 0.8 < res.chi2_red < 1.3
    assert res.dof == res.model.ndata - res.model.pset.nfree      # no padded pixels in dof


def test_sb1_fits_primary_only(synth):
    res, _ = _fit(synth, nstar=1)
    _, _, rv, err, _ = rv_table(res)
    # the secondary (up to 60% of primary depth) biases the SB1 fit but not by more than ~ its separation
    assert np.all(np.abs(rv[:, 0] - synth["rv"][:, 0]) < 40)


def test_fixed_parameter_override_and_tie(synth):
    res, _ = _fit(synth, overrides=[{"match": "fwhm:LINEA:1", "fixed": True, "value": 0.9}])
    m = res.model
    assert "fwhm:LINEA:1" not in m.pset.names_free()
    assert np.isclose(res.p[m.pset.index["fwhm:LINEA:1"]], 0.9)
    # velocity-consistent per-star width tie
    res, _ = _fit(synth, tie_width="per_star", overrides=[{"match": "eta:*", "fixed": True, "value": 0.2}])
    m = res.model
    w = {n: res.p[m.pset.index["fwhm:%s:1" % n]] for n in ("LINEA", "LINEB", "LINEC")}
    lam0 = {"LINEA": 4471.480, "LINEB": 4713.146, "LINEC": 5875.621}
    assert np.isclose(w["LINEB"] / lam0["LINEB"], w["LINEA"] / lam0["LINEA"])
    assert np.isclose(w["LINEC"] / lam0["LINEC"], w["LINEA"] / lam0["LINEA"])


def test_dlam_recovers_line_offset(synth):
    # shift LINEB in the setup by editing the synthetic spectra: emulate with a wrong lam0 in the line list
    txt = open(synth["lines"]).read().replace("4713.146", "4713.246")
    open(synth["lines"], "w").write(txt)
    res, _ = _fit(synth, dlam=True)
    m = res.model
    i = m.pset.index["dlam:LINEB"]
    assert abs(res.p[i] - (-0.1)) < 5 * res.perr[i] + 0.01


def test_exclusion_and_clean_and_rebin(synth, tmp_path):
    txt = open(synth["setup"]).read().splitlines()
    txt[1] = txt[1].replace("NULL", "LINEA-LINEC")
    open(synth["setup"], "w").write("\n".join(txt) + "\n")
    cfg = FitConfig(nstar=2, plot=False, xclude=True)
    ds = build_dataset(synth["setup"], synth["lines"], cfg, str(synth["dir"]))
    assert ds.segments[0][0] is None and ds.segments[0][2] is None and ds.segments[0][1] is not None
    cfg = FitConfig(nstar=2, plot=False, xclude=False)
    ds2 = build_dataset(synth["setup"], synth["lines"], cfg, str(synth["dir"]))
    assert ds2.segments[0][0] is not None
    # S/N clean: median(flux/err) ~ 150 * flux ~ 100+ ; clean=1e4 removes everything
    with pytest.raises(ValueError):
        build_dataset(synth["setup"], synth["lines"], FitConfig(clean=1e4), str(synth["dir"]))
    # rebin by 2 halves the pixel count
    a = build_dataset(synth["setup"], synth["lines"], FitConfig(rebin=False), str(synth["dir"])).ndata
    b = build_dataset(synth["setup"], synth["lines"], FitConfig(rebin=True), str(synth["dir"])).ndata
    assert abs(b - a / 2) / a < 0.02


def test_stacking_masks_and_averages(synth):
    lines = open(synth["setup"]).read().splitlines()
    # epochs 1 and 2 form one stacked group (bin column = 1 for the follower)
    lines[2] = lines[2].replace("\t0\t0\tNULL", "\t1\t0\tNULL")
    open(synth["setup"], "w").write("\n".join(lines) + "\n")
    cfg = FitConfig(nstar=2, plot=False, stack=True)
    ds = build_dataset(synth["setup"], synth["lines"], cfg, str(synth["dir"]))
    assert ds.nspec == 4
    assert np.isclose(ds.epochs[0].hjd, 60005.123)          # mean of the two stacked epochs
    assert np.isclose(ds.epochs[1].hjd, 60020.123)          # untouched third epoch
    # noise of the stacked epoch is reduced by sqrt(2)
    assert np.isclose(ds.segments[0][0].sig[0] * np.sqrt(2), ds.segments[1][0].sig[0], rtol=1e-6)


def test_sparsity_matches_dense_jacobian(synth):
    cfg = FitConfig(nstar=2, plot=False, tie_width="per_star")
    ds = build_dataset(synth["setup"], synth["lines"], cfg, str(synth["dir"]))
    ps = build_parameters(ds, cfg)
    m = Model(ds, cfg, ps)
    x = ps.x0()
    S = m.sparsity().toarray() > 0
    r0 = m.residuals(x)
    for j in range(x.size):
        dx = np.zeros_like(x)
        dx[j] = 1e-5 * max(1.0, abs(x[j]))
        d = m.residuals(x + dx) - r0
        assert not np.any((np.abs(d) > 1e-12) & ~S[:, j]), ps.names_free()[j]


def test_vrot_mode_with_placeholder_profile(synth):
    res, _ = _fit(synth, nstar=1, vrot=True, resolution=40000.0)
    assert np.all(np.isfinite(res.p)) and res.model.cfg.vrot
    assert all(n.startswith(("ampl", "vsini", "rv")) for n in res.model.pset.names_free())


def test_idl_vector_roundtrip(synth, tmp_path):
    """positional IDL vector -> named parameters -> same model as pyrv's own parameter vector."""
    from pyrv.legacy_idl import IdlDump, idl_vector_to_named
    cfg = FitConfig(nstar=2, plot=False, dlam=True, legacy=True)
    ds = build_dataset(synth["setup"], synth["lines"], cfg, str(synth["dir"]))
    ps = build_parameters(ds, cfg)
    m = Model(ds, cfg, ps)
    names = [l.name for l in ds.lines]
    ns, NL, N = 2, len(names), ds.nspec
    rng = np.random.default_rng(1)
    par = rng.uniform(0.1, 1.0, 3 * ns * NL + ns * N + NL - 1)
    dump = IdlDump(ns, N, NL, par, par * 0, names, np.zeros(NL), np.zeros((0, 6)), 0.0)
    d = idl_vector_to_named(dump, cfg, m.labels)
    assert d["ampl:%s:2" % names[1]] == par[ns * 1 + 1]
    assert d["fwhm:%s:1" % names[2]] == par[ns * NL + ns * 2]
    assert d["fwhm_l:%s:1" % names[0]] == par[2 * ns * NL]
    assert d["rv:%s:2" % m.labels[3]] == par[3 * ns * NL + ns * 3 + 1]
    assert d["dlam:%s" % names[2]] == par[3 * ns * NL + ns * N + 1]


def _scale_declared_snr(synth, factor):
    """Declare a S/N `factor` times higher than the true one (errors underestimated by `factor`)."""
    out = []
    for ln in open(synth["setup"]).read().splitlines():
        if ln.startswith("#"):
            out.append(ln)
            continue
        t = ln.split("\t")
        t[3] = "%g" % (float(t[3]) * factor)
        out.append("\t".join(t))
    open(synth["setup"], "w").write("\n".join(out) + "\n")


def test_noise_model_recovers_error_scale_and_calibrates_errors(synth):
    _scale_declared_snr(synth, 2.5)
    plain, _ = _fit(synth)
    assert plain.chi2_red > 4.0                                   # errors too small by 2.5 -> chi2_red ~ 6
    res, _ = _fit(synth, noise="epoch_line")
    assert 0.9 < res.chi2_red < 1.1
    f = np.array(list(res.noise_scale.values()))
    assert np.all(np.abs(f - 2.5) < 0.4), (f.min(), f.max())
    _, _, rv, err, _ = rv_table(res)
    assert np.all(np.abs((rv - synth["rv"]) / err) < 5)
    # per-line scale: a single factor per line
    res2, _ = _fit(synth, noise="line")
    assert len({round(v, 6) for (l, e), v in res2.noise_scale.items() if l == 0}) == 1
    assert res.chi2_unscaled > 4 * res.chi2 / 2             # original sigmas gave a much larger chi2


def test_voigt_sum_eta_equivalent_to_components_and_flags_pegged(synth):
    a, _ = _fit(synth, voigt_param="components")
    b, _ = _fit(synth, voigt_param="sum_eta")
    assert abs(a.chi2 - b.chi2) / a.chi2 < 2e-3
    assert "eta:LINEB:1" in b.model.pset.index and "fwhm_l:LINEB:1" not in b.model.pset.index
    m = b.model
    fg, fl, fv = m.voigt_widths(b.p, 1, 0)
    assert abs(fg - 0.8) < 0.15 and abs(fl - 0.3) < 0.15            # true: f_G = 0.8, f_L = 2*0.15
    assert fv > max(fg, fl) * 0.99 and fv < fg + fl + 1e-9


def test_pure_lorentzian_voigt_has_finite_errors(tmp_path):
    """A pure-Lorentzian 'V' line used to give FWHM_G -> 0 with an absurd error; now eta is pegged near 1 and the
    sum-width error stays small."""
    from pyrv.profiles import profile
    rng = np.random.default_rng(3)
    lam = np.arange(4800.0, 4925.0, 0.1)
    rows = []
    for e, rv in enumerate((-30.0, 10.0, 55.0, 80.0)):
        wc = 4861.325 * (1 + rv / 299792.458)
        f = 1 - 0.5 * profile("L", lam - wc, 3.0) + rng.normal(0, 0.005, lam.size)
        np.savetxt(tmp_path / ("e%d.txt" % e), np.c_[lam, f])
        rows.append("e%d.txt %g 0 200 3 %d 0 0 NULL 1" % (e, rv + 3, e))
    (tmp_path / "s.txt").write_text("\n".join(rows) + "\n")
    (tmp_path / "l.lst").write_text("HBETA 4861.325 4800 4925 A A V G\n")
    res = run_fit(str(tmp_path / "s.txt"), str(tmp_path / "l.lst"),
                  FitConfig(nstar=1, plot=False, use_err=True), data_dir=str(tmp_path), verbose=0)
    m = res.model
    w = m.pset.index["fwhm:HBETA:1"]
    eta = m.pset.index["eta:HBETA:1"]
    assert abs(res.p[w] - 3.0) < 0.1 and res.perr_scaled[w] < 0.1
    assert res.p[eta] > 0.9
    assert "ETA" in __import__("pyrv.results", fromlist=["x"]).format_report(res)


def test_lm_and_trf_solvers_agree(synth):
    a, _ = _fit(synth, solver="lm")
    b, _ = _fit(synth, solver="trf")
    assert abs(a.chi2 - b.chi2) / b.chi2 < 1e-3
    assert np.allclose(rv_table(a)[2], rv_table(b)[2], atol=0.05)


def test_lm_respects_bounds_and_converges_on_rosenbrock_like_problem():
    from pyrv.lm import lm_bounded
    import scipy.sparse as sp
    # residuals of a banana function, with the unconstrained minimum (1, 1) outside the box x0 <= 0.5
    f = lambda x: np.array([10 * (x[1] - x[0] ** 2), 1 - x[0]])
    jac = lambda x: sp.csr_matrix(np.array([[-20 * x[0], 10.0], [-1.0, 0.0]]))
    r = lm_bounded(f, jac, np.array([-1.2, 1.0]), np.array([-2.0, -2.0]), np.array([0.5, 2.0]))
    assert r.x[0] <= 0.5 + 1e-12 and abs(r.x[0] - 0.5) < 1e-6 and r.active_mask[0] == 1
    r2 = lm_bounded(f, jac, np.array([-1.2, 1.0]), np.array([-2.0, -2.0]), np.array([2.0, 2.0]))
    assert np.allclose(r2.x, [1.0, 1.0], atol=1e-6)
