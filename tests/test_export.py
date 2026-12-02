import numpy as np
import pytest

from pyrv import FitConfig, run_fit
from pyrv.results import export_combofit, rv_covariance, rv_table


def _fit(synth, nstar=2, **kw):
    return run_fit(synth["setup"], synth["lines"], FitConfig(nstar=nstar, plot=False, **kw),
                   data_dir=str(synth["dir"]), verbose=0)


def test_covariance_is_a_valid_pair_covariance(synth):
    res = _fit(synth)
    cov = rv_covariance(res)
    _, _, _, _, es = rv_table(res)
    assert np.all(np.isfinite(cov))
    assert np.all(np.abs(cov) <= es[:, 0] * es[:, 1] * (1 + 1e-6))      # |rho| <= 1


def test_export_table_and_snippet(synth, tmp_path):
    res = _fit(synth)
    csv = tmp_path / "x.csv"
    snip = export_combofit(res, str(csv), instrument="HERMES", time_reference="heliocentric", time_scale="utc",
                           yaml_file=str(tmp_path / "x.yaml"))
    a = np.genfromtxt(csv, delimiter=",", names=True, dtype=None, encoding=None)
    assert len(a) == synth["rv"].shape[0]
    _, _, rv, _, es = rv_table(res)
    assert np.allclose(a["rv1"], rv[:, 0], atol=1e-4) and np.allclose(a["err2"], es[:, 1], atol=1e-4)
    assert "kind: pairs" in snip and "reference: heliocentric" in snip and "instrument: HERMES" in snip
    assert (tmp_path / "x.yaml").read_text().count("cov12: cov12") == 1


def test_formal_errors_option_rescales_covariance(synth, tmp_path):
    res = _fit(synth)
    export_combofit(res, str(tmp_path / "s.csv"), errors="scaled")
    export_combofit(res, str(tmp_path / "f.csv"), errors="formal")
    s = np.genfromtxt(tmp_path / "s.csv", delimiter=",", names=True, dtype=None, encoding=None)
    f = np.genfromtxt(tmp_path / "f.csv", delimiter=",", names=True, dtype=None, encoding=None)
    k = res.chi2_red
    assert np.allclose(s["err1"] ** 2, f["err1"] ** 2 * k, rtol=1e-3)
    assert np.allclose(s["cov12"], f["cov12"] * k, rtol=1e-3, atol=1e-8)


def test_sb1_export_has_no_secondary(synth, tmp_path):
    res = _fit(synth, nstar=1)
    export_combofit(res, str(tmp_path / "sb1.csv"))
    txt = (tmp_path / "sb1.csv").read_text().splitlines()[1]
    assert txt.split(",")[3] == "nan"


def test_loads_into_combofit(synth, tmp_path):
    cf = pytest.importorskip("combofit")
    res = _fit(synth)
    export_combofit(res, str(tmp_path / "x.csv"), instrument="SYN")
    a = np.genfromtxt(tmp_path / "x.csv", delimiter=",", names=True)
    d = cf.RadialVelocity.from_pairs(a["t"], a["rv1"], a["err1"], a["rv2"], a["err2"], cov12=a["cov12"], instrument="SYN")
    assert len(d.rv) == 2 * len(a)


def test_time_format_is_guessed_and_overridable(synth, tmp_path):
    res = _fit(synth)
    s1 = export_combofit(res, str(tmp_path / "a.csv"))
    assert "format: mjd" in s1 and "was guessed" in s1           # synthetic HJDs are ~ 6e4
    s2 = export_combofit(res, str(tmp_path / "b.csv"), time_format="rjd")
    assert "format: rjd" in s2 and "guessed" not in s2
