"""Fit configuration (replaces the IDL keyword soup and the ``common`` blocks)."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

from .constants import C_KMS, C_KMS_LEGACY


@dataclass
class IntrinsicConfig:
    """Intrinsic (non-rotating) line profile used in ``vrot`` mode.

    kind:
      ``placeholder``  Gaussian of ``placeholder_kms`` (sigma) -- what RVmeas8 does for spt='NULL'.
      ``tlusty``       interpolation in a TLUSTY grid directory (``grid_dir``).
    ``teff`` / ``logg`` are per star (lists of length nstar).
    """
    kind: str = "placeholder"
    grid_dir: Optional[str] = None
    teff: List[float] = field(default_factory=lambda: [35000.0, 30000.0])
    logg: List[float] = field(default_factory=lambda: [4.0, 4.0])
    vt: Optional[int] = None            # microturbulence tag in file names (None = auto)
    medium: str = "air"                 # medium of the grid wavelengths: 'air' (TLUSTY OSTAR/BSTAR: verified) or 'vacuum'
    placeholder_kms: float = 5.0


@dataclass
class FitConfig:
    # --- model -----------------------------------------------------------
    nstar: int = 1                       # 1 = SB1, 2 = SB2
    vrot: bool = False                   # fit vsini with a model profile instead of an analytic profile
    dlam: bool = False                   # fit a wavelength offset per line (relative to the first line)
    local_cont: bool = False             # per-(epoch,line) continuum offset + slope
    tie_width: str = "none"              # 'none' | 'per_star' (syncro_indiv) | 'both' (syncro_both)
    tie_ampl: str = "none"               # 'none' | 'per_star' (dilution)
    legacy: bool = False                 # reproduce RVmeas8 width/EW conventions and constants
    # --- data ------------------------------------------------------------
    use_err: bool = True                 # use error spectrum / S/N estimate as sigma; else sigma = 1
    clean: float = 0.0                   # drop (epoch,line) when median(flux/err) < clean (needs use_err)
    xclude: bool = True                  # honour the per-epoch exclusion list of the setup file
    rebin: bool = False                  # apply the per-epoch 'smooth' factor of the setup file
    stack: bool = False                  # stack epochs according to the 'bin' column
    # --- rotation / instrument (vrot mode) ----------------------------------
    resolution: Optional[float] = None   # instrumental resolving power R; None = no instrumental broadening
    limb_darkening: float = 0.3          # linear LD coefficient of the rotation kernel
    dv_kms: float = 0.5                  # velocity step of the template grid
    intrinsic: IntrinsicConfig = field(default_factory=IntrinsicConfig)
    # --- phase 3: robustness / starting values ---------------------------------------
    auto_init: bool = False              # estimate starting RVs from the data (grid search); overrides setup-file guesses
    multi_start: bool = False            # fit from the setup-file guesses AND from the automatic ones, keep the lower chi2
    init_fwhm_kms: float = 0.0           # template width of the starting-RV search (0 = per-line widths from the data)
    clip_sigma: float = 0.0              # >0: reject pixels deviating more than this many robust sigmas (cosmic rays...)
    clip_side: str = "both"              # 'both' | 'up' (flux above the model) | 'down'
    clip_iter: int = 3
    clip_max_frac: float = 0.1           # never clip more than this fraction of a window
    vmacro_kms: float = 0.0              # Gaussian macroturbulence added to the rotation kernel (vrot mode; fixed)
    # --- noise model / line shape parametrisation (phase 2) -----------------------
    noise: str = "none"                  # 'none' | 'line' | 'epoch_line': fitted error-scale factor per line / per window
    noise_iter: int = 4                  # max re-weighting iterations
    voigt_param: str = "sum_eta"         # 'sum_eta': (fwhm = f_G + f_L, eta = f_L/fwhm) | 'components': (fwhm = f_G, fwhm_l = f_L)
    # --- optimiser ---------------------------------------------------------
    solver: str = "lm"                   # 'lm' (normal-equation Levenberg-Marquardt + analytic Jacobian) | 'trf' (scipy, finite differences)
    ftol: float = 1e-10
    xtol: float = 1e-10
    gtol: float = 1e-10
    max_nfev: Optional[int] = None
    loss: str = "linear"                 # scipy least_squares loss ('linear', 'soft_l1', 'huber', 'cauchy')
    f_scale: float = 1.0
    # --- parameter defaults --------------------------------------------------
    rv_bounds: Tuple[float, float] = (-300.0, 700.0)
    init_ampl: Optional[List[float]] = None    # per star
    init_width: Optional[List[float]] = None   # per star (A for FWHM, km/s for vsini)
    init_widthl: Optional[List[float]] = None  # per star: Lorentzian FWHM (A) for Voigt lines
    dlam_bounds: Tuple[float, float] = (-5.0, 5.0)
    # --- user overrides: list of {"match": "fwhm:*:1", "fixed": bool, "value": x, "min": a, "max": b, "tie": name}
    overrides: List[Dict[str, Any]] = field(default_factory=list)
    # --- output -----------------------------------------------------------
    plot: bool = True

    @property
    def use_sum_eta(self) -> bool:
        """Voigt lines use the (sum width, Lorentzian fraction) parametrisation."""
        return self.voigt_param == "sum_eta" and not self.legacy and not self.vrot

    @property
    def c_kms(self) -> float:
        return C_KMS_LEGACY if self.legacy else C_KMS

    def validate(self) -> None:
        if self.nstar not in (1, 2):
            raise ValueError("nstar must be 1 or 2")
        if self.tie_width not in ("none", "per_star", "both"):
            raise ValueError("tie_width must be 'none', 'per_star' or 'both'")
        if self.noise not in ("none", "line", "epoch_line"):
            raise ValueError("noise must be 'none', 'line' or 'epoch_line'")
        if self.clip_side not in ("both", "up", "down"):
            raise ValueError("clip_side must be 'both', 'up' or 'down'")
        if self.solver not in ("lm", "trf"):
            raise ValueError("solver must be 'lm' or 'trf'")
        if self.voigt_param not in ("sum_eta", "components"):
            raise ValueError("voigt_param must be 'sum_eta' or 'components'")
        if self.tie_ampl not in ("none", "per_star"):
            raise ValueError("tie_ampl must be 'none' or 'per_star'")
        if self.intrinsic.kind not in ("placeholder", "tlusty"):
            raise ValueError("intrinsic.kind must be 'placeholder' or 'tlusty'")
        if self.intrinsic.kind == "tlusty" and not self.intrinsic.grid_dir:
            raise ValueError("intrinsic.grid_dir is required for kind='tlusty'")

    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FitConfig":
        d = dict(d)
        intr = d.pop("intrinsic", None)
        known = {f.name for f in fields(cls)}
        bad = set(d) - known
        if bad:
            raise ValueError("unknown config keys: %s" % ", ".join(sorted(bad)))
        cfg = cls(**d)
        if intr:
            cfg.intrinsic = IntrinsicConfig(**intr)
        for k in ("rv_bounds", "dlam_bounds"):
            setattr(cfg, k, tuple(getattr(cfg, k)))
        cfg.validate()
        return cfg
