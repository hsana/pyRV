import numpy as np
import pytest

from pyrv.profiles import profile

C = 299792.458


def _lines():
    # name lam0 wstart wend ae1 ae2 gl1 gl2 yr
    return [("LINEA", 4471.480, 4465.0, 4478.0, "A", "A", "G", "G"),
            ("LINEB", 4713.146, 4707.0, 4719.0, "A", "A", "V", "G"),
            ("LINEC", 5875.621, 5869.0, 5882.0, "A", "A", "L", "G")]


@pytest.fixture
def synth(tmp_path):
    """Synthetic SB2 data set: 5 epochs, 3 lines, known RVs, noise 1/S2N, ASCII readmode 3."""
    rng = np.random.default_rng(42)
    snr = 150.0
    rv_true = np.array([[60., -120.], [-80., 150.], [20., -40.], [95., -190.], [-30., 55.]])
    lam = np.arange(4400.0, 6000.0, 0.05)
    lines = _lines()
    width = {"LINEA": (0.9, 1.2), "LINEB": (0.8, 1.1), "LINEC": (1.0, 1.4)}
    ampl = {"LINEA": (0.35, 0.20), "LINEB": (0.30, 0.15), "LINEC": (0.40, 0.25)}
    wl = {"LINEB": (0.15, 0.2)}
    rows = []
    for e in range(rv_true.shape[0]):
        flux = np.ones_like(lam)
        for (name, lam0, *_rest, k1, k2) in [(l[0], l[1], l[2], l[3], l[6], l[7]) for l in lines]:
            for s, kind in enumerate((k1, k2)):
                wc = lam0 * (1 + rv_true[e, s] / C)
                w2 = wl.get(name, (0.0, 0.0))[s] * 2 if kind == "V" else None
                flux -= ampl[name][s] * profile(kind, lam - wc, width[name][s], w2)
        flux = flux + rng.normal(0, 1 / snr, lam.size)
        tag = "%.5f" % (60000.0 + 10 * e + 0.123)
        np.savetxt(tmp_path / ("sp%d.txt" % e), np.c_[lam, flux], fmt="%.6f")
        rows.append("sp%d.txt\t%g\t%g\t%g\t3\t%s\t0\t0\tNULL\t2" % (e, rv_true[e, 0] + 5, rv_true[e, 1] - 8, snr, tag))
    (tmp_path / "setup.txt").write_text("#PATH v1 v2 S2N mode tag bin buffer xcl smooth\n" + "\n".join(rows) + "\n")
    (tmp_path / "lines.lst").write_text("\n".join(
        "%s %.3f %g %g %s %s %s %s 0.4,1.05 test" % l for l in lines) + "\n")
    return dict(dir=tmp_path, setup=str(tmp_path / "setup.txt"), lines=str(tmp_path / "lines.lst"),
                rv=rv_true, snr=snr)
