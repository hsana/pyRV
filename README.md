# pyrv

Multi-line, multi-epoch **radial-velocity fitting for SB1 and SB2 spectra**. pyrv is a Python port of the IDL tool
`RVmeas8.pro`, with named parameters, YAML configurations, a fast sparse least-squares engine and a set of
robustness tools (error calibration, outlier clipping, automatic starting velocities, MCMC posteriors).

Every spectral line is fitted at every epoch at once, under the constraints that make a binary-star analysis
meaningful:

* all lines of one epoch share the same radial velocity (one per star);
* one line has the same profile parameters at all epochs;
* the stars of a binary can have tied widths (synchronised rotation) or tied amplitudes (constant dilution).

## Features

| | |
|---|---|
| Profiles | Gaussian, Lorentzian, Voigt, per line and per star; or a model-atmosphere profile (TLUSTY grid) broadened by a fitted `v sin i` |
| Systems | SB1 and SB2; emission or absorption lines, per star |
| Parameters | any parameter can be fixed, freed, bounded or tied by name (glob patterns) |
| Systematics | fitted wavelength offset per line (`dlam`), local continuum per window |
| Data | error spectrum or S/N estimate; minimum S/N filter; per-epoch line exclusion list; rebinning and stacking |
| Readers | ASCII (modes 3, 4), FITS 1D (1, 5), FITS tables (2, 7, 8), X-shooter (10, 11), HERMES normalised FITS (12) |
| Errors | formal errors, errors scaled by sqrt(chi2_red), fitted error scale per line or per window (`noise`) |
| Robustness | outlier clipping (cosmic rays), automatic starting RVs, `multi_start` |
| Posteriors | per-epoch RV posteriors and arbitrary parameter subsets (own ensemble sampler, no extra dependency) |
| Output | RVmeas-style report, CSV tables (RVs, parameters, error scales, clipped pixels), multi-page PDF plots, RV table with pair covariances for [combofit](https://github.com/hsana/combofit) orbit fitting |

## Quick start

```bash
micromamba create -n pyrv -c conda-forge python=3.12 numpy scipy astropy matplotlib pyyaml pytest
micromamba activate pyrv
cd pyRV
python -m pip install -e .
pytest -q                                   # 45 tests
pyrv run examples/HD227680_analytic.yaml    # fit from a config file
```

RVmeas8-style command line:

```bash
pyrv legacy --myobj HD227424 --base /path/to/CygOB3 --sb2 --default --noise line --multi-start
```

From Python:

```python
from pyrv import FitConfig, run_fit

cfg = FitConfig(nstar=2, use_err=True, clean=5, rebin=True, multi_start=True, noise="epoch_line", clip_sigma=5)
res = run_fit("obj_setup.txt", "obj_line.lst", cfg, data_dir="DATA/obj", outdir="results/obj")
print(res.chi2_red)
```

## Documentation

* [Installation](docs/installation.md): environments, dependencies, checking the install, troubleshooting.
* [User manual](docs/user_manual.md): input files, running, every option, outputs, recipes, Python API.
* [PLAN.md](PLAN.md): analysis of the IDL code, architecture, design decisions and project status.

## Differences from the IDL code (deliberate)

* **Width conventions**: `fwhm` is the Gaussian FWHM for G and V lines and the Lorentzian FWHM for L lines.
  `legacy: true` restores the IDL conventions, constants and equivalent widths.
* **Degrees of freedom** count only real pixels. IDL counted its `-1` padding, which lowered chi2_red
  (HD227680: IDL 2.8 against 7.3 for the same chi2).
* **Voigt parametrisation** `(fwhm = f_G + f_L, eta = f_L / fwhm)`, so Lorentz-dominated lines no longer send f_G
  to zero with an absurd error.
* **Errors**: formal and scaled errors are both written. Pegged parameters are excluded from the covariance.
* **Solver**: bounded Levenberg-Marquardt with an analytic sparse Jacobian (7 minutes down to 1 minute on an SB2
  with 96 parameters and 94 000 pixels); scipy TRF remains available (`solver: trf`).
* TLUSTY model wavelengths are in air.

## Validation

* HD227680 (SB1, Voigt, rebin): RVs agree with the IDL result to 0.005 km/s. With `--legacy`, the model at the IDL
  best-fit parameters matches IDL pixel by pixel (maximum difference 4e-4 in normalised flux, noise 1.4e-2).
* HD227424, BD+373795, HD227596 (SB2), LSII+3637 (`dlam`) run end to end.
* Synthetic SB2 data with known RVs are recovered by the test suite, including with injected cosmic rays.
* Regression against IDL: see the user manual, section "Comparing with IDL".

## Status and limits

Done: the full RVmeas8 feature set, the Phase 2 error model and the first Phase 3 tools. Not done yet: PoWR and
ATLAS grids, fitting Teff and log g, fitted macroturbulence, blended profiles (HeI 4026 + HeII 4025),
barycentric correction from headers, batch runs. Orbits: export the RVs with `--combofit` and fit them with combofit. Details are in `PLAN.md`.

## License

BSD 3-Clause; see `LICENSE`.
