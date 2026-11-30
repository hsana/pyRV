"""Dataset: epochs x lines of spectral windows, with rebinning, stacking, exclusion and S/N cleaning."""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .config import FitConfig
from .io.linelist import LineDef, read_linelist
from .io.setup import EpochRow, read_setup
from .io.spectra import Spectrum, read_spectrum, rebin_boxcar


@dataclass
class Segment:
    """One line window of one epoch."""
    wave: np.ndarray
    flux: np.ndarray
    sig: np.ndarray


@dataclass
class Epoch:
    name: str
    tag: str
    hjd: float
    rv_guess: List[float]
    snr: float


class Dataset:
    def __init__(self, epochs: List[Epoch], lines: List[LineDef], segments: List[List[Optional[Segment]]], nstar: int):
        self.epochs = epochs
        self.lines = lines
        self.segments = segments          # segments[epoch][line] -> Segment or None
        self.nstar = nstar

    @property
    def nspec(self):
        return len(self.epochs)

    @property
    def nline(self):
        return len(self.lines)

    @property
    def ndata(self):
        return sum(s.wave.size for row in self.segments for s in row if s is not None)

    def summary(self) -> str:
        used = sum(1 for row in self.segments for s in row if s is not None)
        return "%d epochs, %d lines, %d (epoch,line) windows, %d pixels" % (
            self.nspec, self.nline, used, self.ndata)


def _stack(group: List[Spectrum], rows: List[EpochRow], lines: List[LineDef]) -> Spectrum:
    """Inverse-variance stack of epochs (RVmeas8 /bin).  Lines excluded in *some* members are masked in
    those members only; lines excluded in *all* members stay excluded in the stack."""
    ref = group[0]
    num = np.zeros_like(ref.flux, dtype=float)
    den = np.zeros_like(ref.flux, dtype=float)
    for sp, row in zip(group, rows):
        w, f, e = sp.wave, sp.flux, sp.err
        if w.size != ref.wave.size or np.max(np.abs(w - ref.wave)) > 0.02:
            warnings.warn("stacking %s: wavelength grid differs from %s; interpolating" % (sp.name, ref.name))
            f = np.interp(ref.wave, w, f)
            e = np.interp(ref.wave, w, e)
        wt = 1.0 / e ** 2
        for ln in lines:
            if ln.name in row.excluded and not all(ln.name in r.excluded for r in rows):
                wt = np.where((ref.wave >= ln.wstart) & (ref.wave <= ln.wend), 0.0, wt)
        num += f * wt
        den += wt
    with np.errstate(divide="ignore", invalid="ignore"):
        flux = num / den
        err = 1.0 / np.sqrt(den)
    return Spectrum(ref.wave, flux, err, float(np.nanmean([s.hjd for s in group])), ref.name)


def build_dataset(setup_file: str, line_file: str, cfg: FitConfig, data_dir: Optional[str] = None) -> Dataset:
    rows = read_setup(setup_file)
    lines = read_linelist(line_file)

    spectra: List[Spectrum] = []
    for r in rows:
        path = os.path.join(data_dir, r.path) if data_dir else r.path
        sp = read_spectrum(path, r.readmode, r.snr, r.tag)
        if cfg.rebin and r.smooth > 1:
            w, f, e = rebin_boxcar(sp.wave, sp.flux, sp.err, r.smooth)
            if cfg.legacy:   # IDL allocates the rebinned arrays with make_array(...,value=-1.) = float32
                w, f, e = (a.astype(np.float32).astype(np.float64) for a in (w, f, e))
            sp = Spectrum(w, f, e, sp.hjd, sp.name)
        spectra.append(sp)

    # stacking ----------------------------------------------------------------
    if cfg.stack:
        starts = [i for i, r in enumerate(rows) if r.bin == 0]
        if not starts or starts[0] != 0:
            raise ValueError("first epoch of the setup file must have bin=0 when stacking")
        groups = [list(range(a, b)) for a, b in zip(starts, starts[1:] + [len(rows)])]
        new_rows, new_spec = [], []
        for g in groups:
            first = rows[g[0]]
            if len(g) == 1:
                new_spec.append(spectra[g[0]])
                new_rows.append(first)
                continue
            members = [rows[i] for i in g]
            sp = _stack([spectra[i] for i in g], members, lines)
            excl = set.intersection(*[m.excluded for m in members])
            new_rows.append(EpochRow(first.path, first.rv_guess, first.snr, first.readmode, first.tag,
                                     0, first.buffer, excl, first.smooth))
            new_spec.append(sp)
        rows, spectra = new_rows, new_spec

    epochs, segments = [], []
    for r, sp in zip(rows, spectra):
        epochs.append(Epoch(os.path.basename(r.path), r.tag, sp.hjd, list(r.rv_guess), r.snr))
        row_segs: List[Optional[Segment]] = []
        for ln in lines:
            seg = None
            m = (sp.wave >= ln.wstart) & (sp.wave <= ln.wend) & np.isfinite(sp.flux) & np.isfinite(sp.err) & (sp.err > 0)
            if m.sum() >= 3 and not (cfg.xclude and ln.name in r.excluded):
                f, e = sp.flux[m], sp.err[m]
                if cfg.use_err and cfg.clean > 0 and np.median(f / e) < cfg.clean:
                    seg = None
                else:
                    seg = Segment(sp.wave[m].astype(float), f.astype(float),
                                  (e if cfg.use_err else np.ones_like(e)).astype(float))
            row_segs.append(seg)
        segments.append(row_segs)

    # drop lines without any usable window (their parameters would be unconstrained)
    keep = [j for j in range(len(lines)) if any(segments[i][j] is not None for i in range(len(epochs)))]
    dropped = [lines[j].name for j in range(len(lines)) if j not in keep]
    if dropped:
        warnings.warn("lines without any usable data are dropped: %s" % ", ".join(dropped))
    if not keep:
        raise ValueError("no usable data in any line window")
    lines = [lines[j] for j in keep]
    segments = [[row[j] for j in keep] for row in segments]
    return Dataset(epochs, lines, segments, cfg.nstar)
