"""Reader for the epoch ('setup') file.

Columns (whitespace separated, '#' starts a comment):

    PATH v1_guess v2_guess S2N readmode tag bin buffer xcl_list smooth

Older layouts are recognised by column count: 10 (full), 9 (no v2), 8 (no exclusion list: ... bin smooth),
7 (no v2, no exclusion list).  ``xcl_list`` is ``NULL`` or ``LINE1-LINE2-...``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Set


@dataclass
class EpochRow:
    path: str
    rv_guess: List[float]
    snr: float
    readmode: int
    tag: str
    bin: int = 0
    buffer: str = "0"
    excluded: Set[str] = field(default_factory=set)
    smooth: int = 1


def _excl(s: str) -> Set[str]:
    if s.upper() == "NULL":
        return set()
    return {x.strip() for x in s.split("-") if x.strip()}


def read_setup(filename: str) -> List[EpochRow]:
    rows: List[EpochRow] = []
    with open(filename) as fh:
        for lineno, raw in enumerate(fh, 1):
            txt = raw.split("#", 1)[0].strip()
            if not txt:
                continue
            t = txt.split()
            n = len(t)
            try:
                if n == 10:
                    path, v1, v2, snr, mode, tag, bn, buf, xcl, sm = t
                    rvs = [float(v1), float(v2)]
                elif n == 9:
                    path, v1, snr, mode, tag, bn, buf, xcl, sm = t
                    rvs = [float(v1), 0.0]
                elif n == 8:
                    path, v1, v2, snr, mode, tag, bn, sm = t
                    buf, xcl = "0", "NULL"
                    rvs = [float(v1), float(v2)]
                elif n == 7:
                    path, v1, snr, mode, tag, bn, sm = t
                    buf, xcl = "0", "NULL"
                    rvs = [float(v1), 0.0]
                else:
                    raise ValueError("expected 7-10 columns, found %d" % n)
                rows.append(EpochRow(path=path, rv_guess=rvs, snr=float(snr), readmode=int(mode), tag=tag,
                                     bin=int(bn), buffer=buf, excluded=_excl(xcl), smooth=max(int(sm), 1)))
            except ValueError as exc:
                raise ValueError("%s:%d: %s: %r" % (filename, lineno, exc, raw.rstrip())) from None
    if not rows:
        raise ValueError("%s: no epochs found" % filename)
    return rows
