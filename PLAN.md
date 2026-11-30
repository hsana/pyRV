# pyRV: port of RVmeas8.pro (IDL) to Python

Source: `/Users/hugues/PROJECTS/OBJECTS/CygOB3/RVmeas8.pro` (1561 lines) plus helpers in `bin/` (mpfit, convol, resample, print_results2, create_dynwts, rd_tfile).
Golden data: `RES/<object>/<object>.res` (IDL outputs for about 55 objects) and `DATA/<object>/` (input).

## 1. What the IDL code does (as actually implemented)

### Inputs
| File | Format | Notes |
|---|---|---|
| Setup file `<obj>_setup.txt` | `PATH v1_guess v2_guess S2N readmode tag bin buffer xcl_list smooth` (whitespace separated, `#` comments) | One row per epoch. `xcl_list` is `NULL` or `LINE1-LINE2-...`. `smooth` is an integer boxcar rebin factor. `bin` groups epochs for stacking. `buffer` is read but unused. |
| Line list `<obj>_line.lst` | `NAME lam0 wstart wend A/E(star1) A/E(star2) G/L/V(star1) G/L/V(star2) [ylo,yhi] comment` | `E` means emission (sign -1). The yrange is plot-only. The files contain typos (`448`, `056`, a trailing `#`), so the parser must validate. |
| Spectra | `readmode` 1-8, 10, 11, 0 (FITS variants, X-shooter, UVES, ASCII) | The examples use mode 3: 2-column ASCII `wave flux`, with S/N taken from the setup file. The HJD is taken from `tag`. |
| Atmosphere models | FASTWIND `OUT.<line>_VT010` tables (161 pts), hardcoded path `/home/hsana/...` | Not present locally. |

### Model (`model`, `profrot`)
- Normalised flux = `1 - sum_stars sign * profile(lam; ampl, wcent, width[, gamma])`, with `wcent = (1 + RV_epoch,star / c) * (lam0 + Dlam_line)`.
- Parameter vector: `[AMPL(star,line) | FWHM or VSINI(star,line) | VOIGT_GAMMA(star,line) | RV(epoch,star) | Dlam(line 2..N) | cont_offset(epoch,line) | cont_slope(epoch,line)]`. Everything is flat and positionally indexed.
- The requirements map onto this structure as follows:
  - Lines in one epoch share one RV: there is one RV parameter per (epoch, star).
  - A line has the same profile at all epochs: profile parameters are indexed by (star, line) only.
  - Systematic RV offset between lines: `Dlam`, in Å, with line 1 as the reference and bounds ±5 Å (`/dlam`).
  - SB1 or SB2: `nstar` is 1 or 2.
  - Fix or fit anything: `parinfo.FIXED` is set by editing the source (there is no user interface for it).
  - Synchronised rotation: `/syncro_both` and `/syncro_indiv` use `TIED` strings with hardcoded indices.
  - `/dilution` ties amplitudes across lines.
  - Local continuum: `/local_cont`.
- Profiles are G, L or V per line and per star. The `/vrot` mode replaces the analytic profile with a tabulated FASTWIND profile. That profile is shifted, convolved with a rotation kernel (FFT, `convol`, `res0=0.02 Å`), optionally convolved with an instrumental profile (`/resol`), and resampled with `resample`. The `NULL` spectral type uses a 5 km/s Gaussian as the intrinsic profile instead.
- Weights:
  - Without `/err`, sigma is 1 for all pixels.
  - With `/err`, sigma is the error column, or `1/S2N` for mode 3.
  - Excluded or invalid (epoch, line) pairs are padded with `flux=-1, sig=1e32`, so they contribute a residual of zero.
- Data selection:
  - `/xclude` uses the per-epoch `xcl_list`.
  - `clean=N` drops an (epoch, line) pair when `median(f/err) < N`. This is the minimum-S/N filter. It only works together with `/err`.
- Rebinning:
  - `smooth` is a boxcar of `s` pixels, weighted by 1/err². The trailing remainder pixels are dropped.
  - `/bin` stacks consecutive epochs by inverse-variance weighting. It requires identical wavelength grids, and excluded line windows are masked per epoch before summing.
- Optimiser: MPFIT (Levenberg-Marquardt with bounds), `ftol=1e-10`, numerical derivatives. This is slow because the whole model is recomputed for every parameter.
- Outputs:
  - `.res` file: per-line AMPL, FWHM, VOIGT_GAM, SIGMA and EW with errors; RV table with HJD; chi2, dof, reduced chi2, Q, RMS; and RV statistics (weighted mean, reduced chi2, P(chi2), a VARIABLE flag).
  - One PS/PDF per line, showing the data and the model per epoch.

### Quirks and probable bugs to settle before or while porting
1. **Width conventions differ between profile types.**
   - G and L use `sigma = FWHM/2.3548`.
   - For L this means `gamma = sigma` is the Lorentz HWHM, so the Lorentz FWHM is 2·FWHM_param/2.3548, not FWHM_param.
   - For V, IDL `voigt(a,u)` is called with `u = dx/sigma` and `a = gamma/sigma`. Its Gaussian part is therefore `exp(-(dx/sigma)²)`, with σ_G = sigma/√2, not sigma. This is probably unintended.
   - `FWHM`, `SIGMA` and `EW` in the `.res` files therefore do not mean the same thing across line types.
   - Plan: reproduce this exactly in a "legacy" mode for regression, then offer a physically consistent mode (`fwhm_g`, `fwhm_l`) as the default.
2. `profrot` is called with `lintype=` but reads `linetype`, so it is always `'G'`. `ew2` is multiplied by `aetype(il,0)` where it should use star 2.
3. `/syncro_both` and `/syncro_indiv` hardcode indices valid only for `nstar=2`. They tie FWHM in Å, which is not a common vsini across lines at different λ. The result is physically wrong unless the lines are close in wavelength.
4. `/dilution` has loop bounds that look wrong for SB1. `mpfit` errors are not rescaled by sqrt(chi2red), which matters for the S/N-estimate case where the sigma itself is a guess. In the HD227680 example chi2red=2.8 and the RV errors are 0.086 km/s.
5. FWHM and gamma hit the bounds, giving `FWHM=0 ± 9646`. This is the Gaussian-width and Lorentz-width degeneracy of the Voigt profile in saturated or wide lines.
6. Hardcoded one-off hacks should not be ported as code: the `NV4944` corr vectors, the `/renorm` per-epoch factors, and the `lr02`/`lr03` setup lists. The general mechanism that replaces them is a per-(epoch, line) continuum parameter or fixed scale.
7. Data-reader bugs: `readxsho` uses `wave` instead of `tmp_w` when smoothing, there is no guard against `s=0`, and `rtabprof` reads a hardcoded file layout.
8. State is passed through `common` blocks, and the `stop` statements make the script interactive. The new code will be a pure-function library.

## 2. Target architecture

```
pyrv/
  io/        setup.py (legacy parser + new YAML/TOML), linelist.py, spectra.py (ascii, FITS, readers registry), results.py
  data/      Spectrum, LineWindow, Dataset (ragged per epoch × line; masks, rebin, stack, S/N filter)
  models/    profiles.py (gauss, lorentz, voigt via scipy.special.wofz / voigt_profile), kernels.py (rotation, macro, instrument),
             atmosphere.py (tabulated profile grids, interpolation), continuum.py
  fit/       parameters.py (named, bounded, fixed, tied via expressions), model.py (assemble residuals), engine.py (least_squares / lmfit),
             sparse Jacobian, uncertainties (covariance, rescaling, bootstrap, MCMC)
  analysis/  rv_stats.py (weighted mean, chi2, variability), orbits (later)
  plot/      per-line epoch grids (matplotlib; PDF)
  cli.py     `pyrv run config.yaml` and `pyrv legacy --myobj HD227680 --sb1 --err --xsmooth ...`
tests/       unit tests plus regression against IDL .res files
```

Key design choices:
- **Named parameter table** (`lmfit`-style: value, min, max, vary, expr) instead of positional vectors. Fix/free/tie is then declared per parameter in config, with patterns like `fwhm[*, HEI*]: fixed 1.8`. Synchronised rotation becomes `vsini[star2] = vsini[star1]` expressions, in velocity space.
- **Residual vector built from a ragged list** of (epoch, line) segments, with no sentinel padding. Excluded segments are simply left out.
- **Sparse Jacobian**: each residual depends only on its line's profile parameters, its epoch's RV, and Dlam/continuum. `scipy.optimize.least_squares(..., jac_sparsity=...)` or analytic derivatives should give a speed-up of one to two orders of magnitude over MPFIT.
- Legacy-input compatibility is kept (same setup/line files, same `.res` layout) so existing workflows still work.

## 3. Phased plan

**Phase 0: baseline and environment (small)**
- Python 3.11+ environment (system Python is 3.9.7, and `lmfit` is not installed). Dependencies: numpy, scipy, astropy, matplotlib, lmfit, pytest.
- Choose 4-5 benchmark objects spanning the features:
  - HD227680: SB1, Voigt, smooth=2, 4 epochs, with a `.res` available.
  - HD227424: SB2, 16 epochs.
  - BD+373795: SB2 with `/syncro_both`.
  - LSII+3637: `/dlam`.
  - One `/bin` case (HD227596).
- Parse the IDL `.res` files into a reference table. Use them as golden targets.

**Phase 1: faithful port (feature parity)**
1. I/O: setup, line list (with validation and clear errors), mode 3 and 4 ASCII readers, FITS readers for modes 1, 2, 5, 7, 8, 0. Readers for exotic modes (6, 10, 11) are done last or on demand.
2. Data layer: line windows, boxcar rebin (S/N weighted), epoch stacking (`bin`), `xcl_list` exclusion, S/N cleaning, and err versus S/N-only weighting.
3. Profiles G/L/V with a `legacy_widths=True` switch that reproduces the IDL conventions exactly (checked numerically against `voigt(a,u)` by re-deriving it from `wofz`).
4. Model assembly: RV per epoch and star, profile parameters per line and star, Dlam, local continuum, SB1/SB2, emission/absorption sign, and ties (syncro_both/indiv, dilution) through a parameter-expression system.
5. Fit engine and `print_results` equivalent (`.res`, same sections), RV statistics, and matplotlib PDFs per line.
6. Rotational mode (`/vrot`): rotation kernel convolution (Gray/Gray-Hubeny with limb darkening, replacing the FFT `convol`), the instrumental resolution flags, and a tabulated profile reader. The intrinsic profile comes from the TLUSTY/PoWR grids (see section 4). The `NULL` Gaussian intrinsic profile is used for regression against IDL.
7. Acceptance: RVs and profile parameters agree with the IDL `.res` within tolerance on the benchmarks (target: RV within a fraction of the formal error, and chi2 within about 1%, where optimiser differences allow).

**Phase 2: clean-up and correctness (opt-in switches, with legacy mode kept)**
- Consistent width definitions (`fwhm_g`, `fwhm_l`, velocity-space widths) and common vsini ties.
- Error scaling by sqrt(chi2red), with a per-line or per-epoch jitter term, so that S/N guesses stop biasing the formal errors.
- Reparametrisation and priors to avoid the Gaussian/Lorentz degeneracy collapse.
- Per-parameter fix/free through config, with no source edits.

**Phase 3: state-of-the-art extensions (prioritise with you)**
- Initial-guess robustness: a cross-correlation or TODCOR grid for SB2 starting RVs, plus multi-start to catch the star 1/star 2 swap.
- Robust fitting: sigma-clipping or Student-t/soft-L1 losses for cosmic rays (replacing most manual `xclude` entries); outlier flagging reported to the user.
- Uncertainties: covariance with rescaling, bootstrap over lines/epochs, optional MCMC (emcee) or nested sampling for SB2 blends.
- Better line physics: macroturbulence (radial-tangential), limb darkening, asymmetric and blended profiles (e.g. HeI4026+HeII4025), wavelength-dependent LSF per instrument, and model-atmosphere grid interpolation in Teff/log g/vsini (FASTWIND/TLUSTY/PoWR).
- Correct time and velocity handling: barycentric correction and HJD/BJD through astropy, and a consistent speed of light (the code uses 299792.5 in one place and 299792.458 in another).
- Downstream: periodogram, SB1/SB2 Keplerian orbit fit (RadVel/rvfit-like), and variability tests.
- Performance and ergonomics: batch run over many objects in parallel, YAML/TOML config, structured outputs (ECSV/JSON/pandas), a notebook-friendly API, packaging (pyproject), CI, and docs.

## 4. Decisions (answered)
1. **IDL is available.** Phase 0 includes a small IDL driver that dumps intermediate arrays (model profiles per epoch and line, parameter vector, residuals) for the benchmark objects, so regression is exact and not limited to the `.res` files.
2. **Atmosphere models** are in `/Users/hugues/DATABASES/ATM_MODELS`: TLUSTY (OSTAR2002 and BSTAR2006 in MW/LMC/SMC, plus BGvispec_v2), PoWR (SMC OB grid, SED text files), and ATLAS9 FITS. The FASTWIND `OUT.*_VT010` tables are not there. So `vrot` mode will use a grid-based model reader (TLUSTY/PoWR spectra, interpolated in Teff/log g, cut to each line window) instead of the FASTWIND per-line tables. The FASTWIND reader stays optional. To check: normalised versus unnormalised spectra, and resolution and sampling of the `.vis` files.
3. **Corrected width conventions are the default**, with legacy IDL conventions behind a regression switch.
4. **Readers needed:** ASCII modes 3 and 4, FITS 1D (modes 1, 5), X-shooter (10, 11), and **HERMES**. HERMES has no reader in RVmeas8.pro, so I need a sample file (or a description of its layout and HJD/BJD header keyword) before writing it.

## 5. Still open
- A sample HERMES spectrum, to define the reader.
- For the grid-based `vrot` mode: which grid (TLUSTY, PoWR) and which Teff/log g range to use for your targets, and whether Teff/log g should be fitted or fixed per star.
- How you want to run IDL for the reference dumps (I would write the IDL driver script, and you run it).

## 6. Status (Phase 0/1 implemented)
Done: package `pyrv/` (I/O, dataset, profiles, kernels, grids, named parameters with ties/overrides, sparse-Jacobian
fit, results/report, plots, CLI, YAML), 20 tests, IDL dump tooling (`tools/make_idl_dump.py`, `pyrv/legacy_idl.py`).
Benchmarks and caveats: see `README.md`. Next: run the IDL dump on the benchmark objects (exact model regression),
then Phase 2 (reparametrisation against the Gaussian/Lorentzian degeneracy, jitter term) and Phase 3.

## 7. Phase 2 (implemented)
- Voigt `(fwhm_sum, eta)` parametrisation, pegged-parameter detection with covariance exclusion, `poorly constrained` warning.
- Noise model (`line` / `epoch_line` error-scale factors), `params.csv` and `noise.csv` outputs.
- Already done earlier: corrected widths, velocity-space ties, per-parameter fix/free via config.
- Not done: jitter *added in quadrature* (the multiplicative scale covers the cases seen so far), automatic initial widths, speed
  (HD227424 SB2: 3 min with the noise model; an analytic/semi-analytic Jacobian is the next lever).

## 8. Speed-up (implemented)
Bounded LM on the normal equations (`pyrv/lm.py`, MINPACK-style monotone scaling, projected active set, two consecutive small
steps required for ftol) plus analytic sparse Jacobian (`Model.jacobian`, `profiles.profile_grad`). 3-7x faster than the
scipy TRF path at equal accuracy (same optimum on all benchmarks); `solver: trf` kept as a cross-check. Further 2x is possible by
caching Jacobian pieces / numba, but the per-iteration cost is now balanced between model, Jacobian and J^T J.

## 9. Phase 3, first slice (implemented)
Starting-RV finder + multi-start, outlier clipping, MCMC posteriors (own sampler), macroturbulence (fixed).
Still open from the Phase-3 list: PoWR/ATLAS grids and Teff/log g fitting, fitted macroturbulence, asymmetric/blended profiles
(HeI4026+HeII4025), barycentric/HJD handling (the HERMES header has BJD/BVCOR), periodogram and Keplerian SB1/SB2 orbit fit,
batch runs over many objects, and a notebook-friendly result object.
