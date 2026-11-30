import numpy as np
import pytest

from pyrv import FitConfig
from pyrv.data import build_dataset
from pyrv.model import Model, build_parameters
from pyrv.profiles import profile, profile_grad


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("kind,w2", [("G", None), ("L", None), ("V", 0.7)])
def test_profile_grad_matches_finite_differences(kind, w2, legacy):
    dx = np.linspace(-3, 3, 61)
    w1 = 1.3
    u, du_dx, du_dw1, du_dw2 = profile_grad(kind, dx, w1, w2, legacy)
    assert np.allclose(u, profile(kind, dx, w1, w2, legacy))
    h = 1e-6
    num_dx = (profile(kind, dx + h, w1, w2, legacy) - profile(kind, dx - h, w1, w2, legacy)) / (2 * h)
    num_w1 = (profile(kind, dx, w1 + h, w2, legacy) - profile(kind, dx, w1 - h, w2, legacy)) / (2 * h)
    assert np.allclose(du_dx, num_dx, atol=1e-7)
    assert np.allclose(du_dw1, num_w1, atol=1e-7)
    if kind == "V":
        num_w2 = (profile(kind, dx, w1, w2 + h, legacy) - profile(kind, dx, w1, w2 - h, legacy)) / (2 * h)
        assert np.allclose(du_dw2, num_w2, atol=1e-7)
    else:
        assert du_dw2 is None


def _check(synth, rtol=2e-4, **kw):
    cfg = FitConfig(nstar=kw.pop("nstar", 2), plot=False, **kw)
    ds = build_dataset(synth["setup"], synth["lines"], cfg, str(synth["dir"]))
    ps = build_parameters(ds, cfg)
    m = Model(ds, cfg, ps)
    x = ps.x0() * (1 + 0.03 * np.random.default_rng(0).standard_normal(ps.nfree))
    lb, ub = ps.bounds()
    x = np.clip(x, lb + 1e-6, ub - 1e-6)
    J = m.jacobian(x).toarray()
    Jn = np.zeros_like(J)
    for j in range(x.size):
        h = 1e-6 * max(1.0, abs(x[j]))
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        Jn[:, j] = (m.residuals(xp) - m.residuals(xm)) / (2 * h)
    scale = np.linalg.norm(Jn, axis=0) + 1e-30
    err = np.linalg.norm(J - Jn, axis=0) / scale
    bad = [(ps.names_free()[j], err[j]) for j in range(x.size) if err[j] > rtol]
    assert not bad, bad
    # structure: analytic Jacobian has no entries outside the declared sparsity
    S = m.sparsity().toarray() > 0
    assert not np.any((np.abs(J) > 0) & ~S)


def test_jacobian_sb2_components(synth):
    _check(synth, voigt_param="components")


def test_jacobian_sb2_sum_eta_dlam_ties(synth):
    _check(synth, dlam=True, tie_width="per_star", tie_ampl="per_star")


def test_jacobian_local_continuum_and_legacy(synth):
    _check(synth, local_cont=True)
    _check(synth, legacy=True, dlam=True)


def test_jacobian_vrot_placeholder(synth):
    _check(synth, nstar=1, vrot=True, resolution=40000.0, rtol=2e-2)
