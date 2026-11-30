"""Named parameter table with bounds, fixed/free flags and ties (replaces MPFIT's positional PARINFO)."""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class Parameter:
    name: str
    value: float
    lower: float = -np.inf
    upper: float = np.inf
    vary: bool = True
    tie: Optional[str] = None       # name of the master parameter (value = master * factor)
    factor: float = 1.0
    unit: str = ""

    def __post_init__(self):
        self.value = float(np.clip(self.value, self.lower, self.upper))


class ParameterSet:
    def __init__(self, params: List[Parameter]):
        self.params = list(params)
        self.index: Dict[str, int] = {p.name: i for i, p in enumerate(self.params)}
        if len(self.index) != len(self.params):
            raise ValueError("duplicate parameter names")
        self._finalise()

    # ------------------------------------------------------------------
    def _root(self, i, depth=0):
        p = self.params[i]
        if p.tie is None:
            return i, 1.0
        if depth > 20 or p.tie not in self.index:
            raise ValueError("bad tie %s -> %s" % (p.name, p.tie))
        r, f = self._root(self.index[p.tie], depth + 1)
        return r, f * p.factor

    def _finalise(self):
        n = len(self.params)
        self.root = np.zeros(n, int)
        self.rfac = np.ones(n)
        for i in range(n):
            self.root[i], self.rfac[i] = self._root(i)
        self.values = np.array([p.value for p in self.params])
        self.lower = np.array([p.lower for p in self.params])
        self.upper = np.array([p.upper for p in self.params])
        free = [i for i, p in enumerate(self.params) if p.vary and p.tie is None]
        self.free_idx = np.array(free, int)
        self.free_col = -np.ones(n, int)           # full index -> column of the free vector (via root), or -1
        pos = {i: k for k, i in enumerate(free)}
        for i in range(n):
            self.free_col[i] = pos.get(int(self.root[i]), -1)
        self.tied_idx = np.array([i for i in range(n) if self.params[i].tie is not None], int)

    # ------------------------------------------------------------------
    @property
    def nfree(self):
        return len(self.free_idx)

    def x0(self):
        return self.values[self.free_idx].copy()

    def bounds(self):
        return self.lower[self.free_idx], self.upper[self.free_idx]

    def expand(self, x) -> np.ndarray:
        """Free vector -> full parameter vector (ties applied)."""
        p = self.values.copy()
        p[self.free_idx] = x
        if self.tied_idx.size:
            p[self.tied_idx] = p[self.root[self.tied_idx]] * self.rfac[self.tied_idx]
        return p

    def names_free(self):
        return [self.params[i].name for i in self.free_idx]

    def match(self, pattern: str) -> List[int]:
        return [i for i, p in enumerate(self.params) if fnmatch.fnmatchcase(p.name, pattern)]

    # ------------------------------------------------------------------
    def apply_overrides(self, rules: List[dict]):
        """Apply user rules: {"match": glob, "fixed": bool, "value": v, "min": a, "max": b, "tie": name, "factor": f}."""
        for rule in rules:
            idx = self.match(rule["match"])
            if not idx:
                raise ValueError("override %r matches no parameter" % rule["match"])
            for i in idx:
                p = self.params[i]
                if "min" in rule:
                    p.lower = float(rule["min"])
                if "max" in rule:
                    p.upper = float(rule["max"])
                if "value" in rule:
                    p.value = float(rule["value"])
                if "tie" in rule:
                    p.tie, p.factor = rule["tie"], float(rule.get("factor", 1.0))
                if "fixed" in rule:
                    p.vary = not rule["fixed"]
                    if rule["fixed"]:
                        p.tie = None if "tie" not in rule else p.tie
                p.value = float(np.clip(p.value, p.lower, p.upper))
        self._finalise()
