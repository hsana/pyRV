"""Regression helpers against RVmeas8 (IDL): read ``idl_dump.txt`` and compare the model pixel by pixel.

``compare_dump`` evaluates the Python model *at the IDL best-fit parameters* (no refit), so any difference is a
difference in the model itself (profile conventions, kernels, ...), not in the optimiser.  A fit-vs-fit comparison
(RVs, widths) is then a separate, softer check.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .config import FitConfig
from .data import build_dataset
from .model import Model, build_parameters


@dataclass
class IdlDump:
    nstar: int
    nspec: int
    nline: int
    par: np.ndarray
    perror: np.ndarray
    lines: List[str]
    lam0: np.ndarray
    data: np.ndarray            # columns: ispec, iline, wave, flux, sig, ymod
    bestnorm: float


def read_idl_dump(path: str) -> IdlDump:
    par, per, lines, lam0, data = [], [], [], [], []
    nstar = nspec = nline = 0
    bestnorm = np.nan
    with open(path) as fh:
        for raw in fh:
            t = raw.split()
            if not t:
                continue
            k = t[0]
            if k.startswith("NSTAR"):      # IDL's I5 field can glue labels to numbers: 'NSTAR    1NSPEC   4NLINE   8'
                nstar, nspec, nline = (int(x) for x in re.findall(r"(?:NSTAR|NSPEC|NLINE)\s*(\d+)", raw))
            elif k == "PAR":
                par.append(float(t[2]))
                per.append(float(t[3]))
            elif k == "LINE":
                lines.append(t[2])
                lam0.append(float(t[3]))
            elif k == "DATA":
                data.append([float(x) for x in t[1:]])
            elif k == "BESTNORM":
                bestnorm = float(t[1])
    return IdlDump(nstar, nspec, nline, np.array(par), np.array(per), lines, np.array(lam0),
                   np.array(data), bestnorm)


def idl_vector_to_named(dump: IdlDump, cfg: FitConfig, labels: List[str]) -> Dict[str, float]:
    """Map the positional MPFIT vector of RVmeas8 to pyrv parameter names."""
    ns, NL, N = dump.nstar, dump.nline, dump.nspec
    par = dump.par
    out: Dict[str, float] = {}
    for il, name in enumerate(dump.lines):
        for s in range(ns):
            out["ampl:%s:%d" % (name, s + 1)] = par[ns * il + s]
            w = par[ns * NL + ns * il + s]
            out["%s:%s:%d" % ("vsini" if cfg.vrot else "fwhm", name, s + 1)] = w
            out["fwhm_l:%s:%d" % (name, s + 1)] = par[2 * ns * NL + ns * il + s]
    for i, lab in enumerate(labels):
        for s in range(ns):
            out["rv:%s:%d" % (lab, s + 1)] = par[3 * ns * NL + ns * i + s]
    i0 = 3 * ns * NL + ns * N
    if cfg.dlam:
        for il in range(1, NL):
            out["dlam:%s" % dump.lines[il]] = par[i0 + il - 1]
        i0 += NL - 1
    if cfg.local_cont:
        for i, lab in enumerate(labels):
            for il, name in enumerate(dump.lines):
                out["cont_off:%s:%s" % (lab, name)] = par[i0 + i * NL + il]
                out["cont_slope:%s:%s" % (lab, name)] = par[i0 + N * NL + i * NL + il]
    return out


def compare_dump(dump_path: str, setup: str, linelist: str, cfg: FitConfig, data_dir=None) -> dict:
    """Evaluate the Python model at the IDL parameters; return pixel-level differences and chi2 values."""
    from .model import epoch_labels
    dump = read_idl_dump(dump_path)
    cfg.legacy = True
    ds = build_dataset(setup, linelist, cfg, data_dir)
    ps = build_parameters(ds, cfg)
    m = Model(ds, cfg, ps)
    named = idl_vector_to_named(dump, cfg, m.labels)
    p = ps.values.copy()
    for name, v in named.items():
        if name in ps.index:
            p[ps.index[name]] = v
    # tied parameters follow their masters
    if ps.tied_idx.size:
        p[ps.tied_idx] = p[ps.root[ps.tied_idx]] * ps.rfac[ps.tied_idx]
    diffs, chi2_py, n_matched = [], 0.0, 0
    idl = {(int(a), int(b)): [] for a, b in dump.data[:, :2]}
    for row in dump.data:
        idl[(int(row[0]), int(row[1]))].append(row[2:])
    name_to_il = {n: i for i, n in enumerate(dump.lines)}
    for ld in m.lines:
        ymod = m.line_model(p, ld)
        chi2_py += float(np.sum(((ld.F - ymod) / ld.S) ** 2))
        il = name_to_il[ds.lines[ld.l].name]
        for e, a, b in ld.bounds:
            ref = np.array(idl.get((e, il), []))
            if ref.size == 0:
                continue
            w_py = ld.W[a:b]
            if ref.shape[0] != w_py.size or np.max(np.abs(ref[:, 0] - w_py)) > 1e-3:
                diffs.append(np.nan)
                continue
            diffs.append(np.max(np.abs(ref[:, 3] - ymod[a:b])))
            n_matched += w_py.size
    d = np.array(diffs)
    return dict(max_abs_model_diff=float(np.nanmax(d)) if d.size else np.nan, n_windows=len(d),
                n_windows_mismatch=int(np.isnan(d).sum()), pixels_matched=n_matched,
                chi2_python_at_idl_par=chi2_py, chi2_idl=dump.bestnorm)
