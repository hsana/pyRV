import numpy as np
import pytest

from pyrv import FitConfig, run_fit
from pyrv.data import build_dataset
from pyrv.init_rv import estimate_initial_rvs
from pyrv.results import rv_table


def _fit(synth, **kw):
    cfg = FitConfig(nstar=kw.pop("nstar", 2), plot=False, **kw)
    return run_fit(synth["setup"], synth["lines"], cfg, data_dir=str(synth["dir"]), verbose=0)


def _inject_cosmics(synth, n_per_epoch=4, height=0.6, seed=7):
    rng = np.random.default_rng(seed)
    injected = []
    for e in range(synth["rv"].shape[0]):
        f = synth["dir"] / ("sp%d.txt" % e)
        a = np.loadtxt(f)
        # place spikes inside the line windows (4465-4478, 4707-4719, 5869-5882)
        win = np.flatnonzero(((a[:, 0] > 4466) & (a[:, 0] < 4477)) | ((a[:, 0] > 4708) & (a[:, 0] < 4718)) |
                             ((a[:, 0] > 5870) & (a[:, 0] < 5881)))
        idx = rng.choice(win, n_per_epoch, replace=False)
        a[idx, 1] += height
        np.savetxt(f, a, fmt="%.6f")
        injected += [(e, round(a[i, 0], 3)) for i in idx]
    return injected


def test_clipping_removes_cosmics_and_restores_rvs(synth):
    _inject_cosmics(synth)
    bad = _fit(synth)
    clean = _fit(synth, clip_sigma=5.0)
    assert clean.clipped is not None and len(clean.clipped) >= 15
    assert clean.chi2_red < bad.chi2_red
    assert abs(clean.chi2_red - 1.0) < 0.2
    _, _, rv, err, _ = rv_table(clean)
    assert np.all(np.abs((rv - synth["rv"]) / err) < 5)
    assert clean.dof == clean.model.ndata - clean.model.pset.nfree


def test_clipping_on_clean_data_removes_almost_nothing(synth):
    res = _fit(synth, clip_sigma=5.0)
    n = len(res.clipped or [])
    assert n <= 0.002 * (res.model.ndata + n)


def test_clip_side_up_ignores_negative_outliers(synth):
    _inject_cosmics(synth, height=-0.6)            # negative spikes
    up = _fit(synth, clip_sigma=5.0, clip_side="up")
    both = _fit(synth, clip_sigma=5.0, clip_side="both")
    assert len(both.clipped) > len(up.clipped) + 10


def test_auto_init_recovers_sb2_from_nothing(synth):
    cfg = FitConfig(nstar=2, rebin=False)
    ds = build_dataset(synth["setup"], synth["lines"], cfg, str(synth["dir"]))
    for e in ds.epochs:
        e.rv_guess = [0.0, 0.0]
    info = estimate_initial_rvs(ds, cfg)
    true = synth["rv"]
    assert np.all(np.abs(info.rv - true) < 40), np.c_[info.rv, true]
    assert np.all(info.amp[:, 0] >= info.amp[:, 1])      # star 1 = stronger lines
    # the real fit started from them converges to the truth
    res = _fit(synth, auto_init=True)
    _, _, rv, err, _ = rv_table(res)
    assert np.all(np.abs((rv - true) / err) < 5)


def test_auto_init_sb1(synth):
    res = _fit(synth, nstar=1, auto_init=True)
    _, _, rv, _, _ = rv_table(res)
    assert np.all(np.abs(rv[:, 0] - synth["rv"][:, 0]) < 40)


def test_vmacro_broadens_template(synth):
    from pyrv.kernels import broaden
    d = np.exp(-0.5 * (np.arange(-300, 301) * 0.5 / 5.0) ** 2)
    a = broaden(d, 0.5, 50.0, None, 0.3, 299792.458, 0.0)
    b = broaden(d, 0.5, 50.0, None, 0.3, 299792.458, 30.0)
    assert b.max() < a.max() and np.isclose(a.sum(), b.sum(), rtol=1e-3)


def test_stretch_sampler_recovers_gaussian():
    from pyrv.mcmc import autocorr_time, stretch_sampler
    mu, sd = np.array([1.0, -2.0]), np.array([0.5, 2.0])
    logp = lambda x: -0.5 * float(np.sum(((x - mu) / sd) ** 2))
    x0 = mu + 0.1 * np.random.default_rng(0).standard_normal((16, 2))
    chain, lps, acc = stretch_sampler(logp, x0, 3000, rng=1)
    flat = chain[600:].reshape(-1, 2)
    assert np.allclose(flat.mean(0), mu, atol=0.1) and np.allclose(flat.std(0), sd, rtol=0.1)
    assert 0.2 < acc < 0.8
    assert np.all(autocorr_time(chain[600:]) < 100)


def test_rv_posteriors_match_formal_errors(synth):
    from pyrv.mcmc import sample_posterior, sample_rv_posteriors
    res = _fit(synth, noise="epoch_line")
    post = sample_rv_posteriors(res, nsteps=1200, seed=3)
    assert len(post) == 5
    ratios = []
    for e, po in post.items():
        for k, name in enumerate(po.names):
            i = res.model.pset.index[name]
            assert abs(po.median[k] - res.p[i]) < 4 * res.perr_scaled[i]
            ratios.append(po.std[k] / res.perr_scaled[i])
    # conditional posterior (profile parameters fixed) is no wider than the formal error, and not absurdly narrow
    assert 0.3 < np.median(ratios) < 1.3, ratios
    j = sample_posterior(res, ["ampl:LINEA:*"], nsteps=400, seed=1)
    assert j.samples.shape[1] == 2 and np.all(j.std > 0)


def test_multi_start_keeps_lowest_chi2(synth):
    # deliberately poor setup guesses: the automatic start must win (or tie)
    txt = open(synth["setup"]).read().splitlines()
    out = []
    for ln in txt:
        if ln.startswith("#"):
            out.append(ln)
            continue
        t = ln.split("\t")
        t[1], t[2] = "0", "0"
        out.append("\t".join(t))
    open(synth["setup"], "w").write("\n".join(out) + "\n")
    cfg = FitConfig(nstar=2, plot=False, multi_start=True)
    res = run_fit(synth["setup"], synth["lines"], cfg, data_dir=str(synth["dir"]), verbose=0)
    _, _, rv, err, _ = rv_table(res)
    assert np.all(np.abs((rv - synth["rv"]) / err) < 5)
    assert 0.8 < res.chi2_red < 1.3
