"""Reader for the line list.

    NAME lam0 wstart wend A/E(star1) A/E(star2) G/L/V(star1) G/L/V(star2) [ylo,yhi] [comment]

``E`` = emission line, ``A`` = absorption.  The y-range is only used for plotting.
Lines that cannot be used (bad wavelength window) are reported and skipped, not silently kept.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple

_YR = re.compile(r"^[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?,[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?$")


@dataclass
class LineDef:
    name: str
    lam0: float
    wstart: float
    wend: float
    emission: Tuple[bool, bool] = (False, False)
    kind: Tuple[str, str] = ("G", "G")
    yrange: Optional[Tuple[float, float]] = None
    comment: str = ""

    @property
    def sign(self):
        return (-1.0 if self.emission[0] else 1.0, -1.0 if self.emission[1] else 1.0)


def read_linelist(filename: str) -> List[LineDef]:
    out: List[LineDef] = []
    seen = set()
    with open(filename) as fh:
        for lineno, raw in enumerate(fh, 1):
            txt = raw.strip()
            if not txt or txt.startswith("#"):
                continue
            t = txt.split()
            where = "%s:%d" % (filename, lineno)
            try:
                if len(t) < 8:
                    raise ValueError("expected at least 8 columns (name lam0 wstart wend A/E A/E G/L/V G/L/V)")
                name = t[0]
                lam0, ws, we = float(t[1]), float(t[2]), float(t[3])
                ae = [x.upper() for x in t[4:6]]
                gl = [x.upper() for x in t[6:8]]
                if any(x not in ("A", "E") for x in ae):
                    raise ValueError("columns 5-6 must be A or E, got %r" % ae)
                if any(x not in ("G", "L", "V") for x in gl):
                    raise ValueError("columns 7-8 must be G, L or V, got %r" % gl)
                rest = t[8:]
                yr = None
                if rest and _YR.match(rest[0]):
                    a, b = rest[0].split(",")
                    yr = (float(a), float(b))
                    rest = rest[1:]
                comment = " ".join(rest)
                if not ws < we:
                    raise ValueError("empty window [%g, %g]" % (ws, we))
                if not (ws < lam0 < we):
                    warnings.warn("%s: lam0=%g is outside the window [%g, %g]" % (where, lam0, ws, we))
                if name in seen:
                    raise ValueError("duplicate line name %s" % name)
                seen.add(name)
            except ValueError as exc:
                warnings.warn("%s: skipping line (%s): %s" % (where, exc, txt))
                continue
            out.append(LineDef(name, lam0, ws, we, (ae[0] == "E", ae[1] == "E"), (gl[0], gl[1]), yr, comment))
    if not out:
        raise ValueError("%s: no valid lines" % filename)
    return out
