import warnings

import numpy as np
import pytest

from pyrv.io import read_linelist, read_setup
from pyrv.io.spectra import rebin_boxcar


def test_setup_full_and_legacy_columns(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("#hdr\n"
                 "a.txt 10 -20 70 3 60000.1 0 0 NULL 2\n"
                 "b.txt 11 -21 70 3 60001.1 1 0 HEI4387-HBETA 4\n")
    rows = read_setup(str(f))
    assert rows[0].rv_guess == [10.0, -20.0] and rows[0].excluded == set() and rows[0].smooth == 2
    assert rows[1].excluded == {"HEI4387", "HBETA"} and rows[1].bin == 1
    f.write_text("a.txt 10 70 3 tag 0 0 NULL 2\nb.txt 1 -2 70 3 tag 0 3\n")
    r = read_setup(str(f))
    assert r[0].rv_guess[0] == 10.0 and r[1].rv_guess == [1.0, -2.0] and r[1].smooth == 3


def test_setup_bad_line_reports_location(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("a.txt 10 -20 70\n")
    with pytest.raises(ValueError, match=r"s\.txt:1"):
        read_setup(str(f))


def test_linelist_parse_and_skip_bad(tmp_path):
    f = tmp_path / "l.lst"
    f.write_text("#HEI4026 4026.072 4021 4031 A A L G 0.4,1.1 x\n"
                 "HEI4387  4387.929  4386 4390  A A  V G 0.0,1.05  PvH (NIST=4387.930)\n"
                 "HEII4541 4541.591  4537 4548  A E  L G 0.5,1.05  PvH/NIST\n"
                 "MGII4481 4481.228  4476 448   A A  G G 0.5,1.05  typo window\n"
                 "HALPHA   6562.800  6550 6580  E  L L 0.5,1.05 missing column\n"
                 "HEI4713  4713.146  4711 4715  A A  G G\n")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        lines = read_linelist(str(f))
    assert [l.name for l in lines] == ["HEI4387", "HEII4541", "HEI4713"]
    assert lines[0].kind == ("V", "G") and lines[0].yrange == (0.0, 1.05)
    assert lines[1].emission == (False, True) and lines[1].sign == (1.0, -1.0)
    assert lines[2].yrange is None
    assert len(w) == 2          # typo window + missing column


def test_rebin_inverse_variance():
    w = np.arange(10.0)
    f = np.arange(10.0)
    e = np.full(10, 0.1)
    w2, f2, e2 = rebin_boxcar(w, f, e, 3)
    assert w2.size == 3 and np.allclose(w2, [1, 4, 7]) and np.allclose(f2, [1, 4, 7])
    assert np.allclose(e2, 0.1 / np.sqrt(3))


def test_idl_dump_header_with_glued_fields(tmp_path):
    from pyrv.legacy_idl import read_idl_dump
    f = tmp_path / "d.txt"
    f.write_text("NSTAR    1NSPEC    4NLINE    8\n"
                 "PAR     0  1.5E-01  2.0E-03\n"
                 "LINE    0 HEI4143    4143.75900\n"
                 "DATA    0    0  4.14E+03  9.9E-01  1.4E-02  9.8E-01\n"
                 "BESTNORM  5.3E+04\n")
    d = read_idl_dump(str(f))
    assert (d.nstar, d.nspec, d.nline) == (1, 4, 8) and d.lines == ["HEI4143"] and d.data.shape == (1, 6)
