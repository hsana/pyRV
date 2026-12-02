# pyrv user manual

1. [What pyrv does](#1-what-pyrv-does)
2. [Input files](#2-input-files)
3. [Running pyrv](#3-running-pyrv)
4. [Configuration reference](#4-configuration-reference)
5. [Parameters and overrides](#5-parameters-and-overrides)
6. [Choosing a model](#6-choosing-a-model)
7. [Errors, noise model and outliers](#7-errors-noise-model-and-outliers)
8. [Starting velocities](#8-starting-velocities)
9. [Rotation mode with model atmospheres](#9-rotation-mode-with-model-atmospheres)
10. [Output files](#10-output-files)
11. [Posteriors with MCMC](#11-posteriors-with-mcmc)
12. [Exporting to combofit](#12-exporting-to-combofit)
13. [Python API](#13-python-api)
14. [Recipes](#14-recipes)
15. [Comparing with IDL](#15-comparing-with-idl)
16. [Performance](#16-performance)
17. [Troubleshooting](#17-troubleshooting)

---

## 1. What pyrv does

pyrv measures the radial velocity of one or two stars at every epoch of a spectroscopic time series by fitting
many spectral lines simultaneously. The model for one wavelength window of one epoch is

    flux(λ) = continuum − Σ_stars sign · profile(λ − λ0·(1 + RV_star(epoch)/c) − Δλ_line; ampl, widths)

with these constraints, built into the parameter structure:

* **one RV per star per epoch**, shared by all lines of that epoch;
* **one set of profile parameters** (amplitude, width, Lorentzian fraction, `v sin i`) **per line and star**, shared
  by all epochs;
* optional ties between lines or stars (synchronised rotation, constant dilution), optional per-line wavelength
  offsets, optional per-window continuum.

All lines, all epochs and all stars are solved in one bounded least-squares problem. The solver uses an analytic
sparse Jacobian, so even SB2 data with a hundred parameters and 10^5 pixels take about a minute.

## 2. Input files

pyrv reads the same three kinds of input as `RVmeas8.pro`.

### 2.1 Setup file (one row per epoch)

Whitespace separated, `#` starts a comment:

```
#PATH            v1_guess v2_guess S2N readmode tag          bin buffer xcl_list      smooth
60797.17465.txt  60       -200     70  3        60797.17465  0   0      NULL          2
60823.99995.txt  -10      40       70  3        60823.99995  0   0      HEI4026-HEI4120  2
```

| Column | Meaning |
|---|---|
| `PATH` | spectrum file, relative to `data_dir` |
| `v1_guess`, `v2_guess` | starting RVs in km/s. `v2_guess` is absent for SB1 files (9 or 7 columns). |
| `S2N` | signal-to-noise estimate used when the file has no error column. `0` or negative means "use the error column" (mode 4) or the header `SNR65` (mode 12). |
| `readmode` | spectrum reader, see 2.3 |
| `tag` | epoch label; for readmode 3 it is also the HJD |
| `bin` | stacking group (used with `stack: true`; 0 = not stacked) |
| `buffer` | unused, kept for compatibility |
| `xcl_list` | `NULL`, or line names to leave out at this epoch, joined by `-` (cosmic ray, bad line) |
| `smooth` | boxcar rebinning factor (used with `rebin: true`; 1 = none) |

Older layouts with 7 to 10 columns are recognised from the column count.

### 2.2 Line list (one row per line)

```
#NAME    lam0       wstart  wend   A/E(1) A/E(2) G/L/V(1) G/L/V(2) [ylo,yhi]  comment
HEI4026  4026.072   4015    4040   A      A      G        G        0.6,1.1     CLL77
HEII4541 4541.591   4537    4548   A      E      L        G        0.9,1.05
```

* `lam0` is the laboratory wavelength (Å, in the same medium as the spectra); `wstart`, `wend` define the fitting window.
* `A` absorption, `E` emission, separately for each star.
* `G`, `L`, `V`: Gaussian, Lorentzian or Voigt profile, separately for each star.
* `ylo,yhi` is only used to set the y-axis of the plots.
* Lines that cannot be used (empty window, bad flag, duplicate name) are skipped with a warning that gives the file
  and line number. Lines with no usable data at any epoch are dropped from the fit.

### 2.3 Spectrum files and readmodes

| Mode | Content |
|---|---|
| 1 | FITS 1D image `<path>.fits` (CRVAL1, CDELT1, CRPIX1); error = 1/S2N |
| 2 | FITS table, extension 1: wavelength (nm), flux, error |
| 3 | ASCII `wave flux`; error = 1/S2N; HJD = `tag` |
| 4 | ASCII `index wave flux [err]`; error column used when S2N ≤ 0 |
| 5 | like 1 but `<path>` is the full file name |
| 7 | FITS table ext 1: `wavelength`, `norm_sky_sub_cr`, `scaled_err_spec` |
| 8 | FITS table ext 13: `eff_wave`, `corr_spec`; error = 1/S2N |
| 10 | X-shooter `<path>_{UVB,VIS,NIR}_norm.fits`, merged, nm → Å |
| 11 | X-shooter `<path>_uvb.fits` |
| 12 | HERMES normalised FITS (extension `SPECTRUM`: `WAVELENGTH`, `FLUX_NORM`); HJD from the header |

Spectra must already be **continuum normalised**. The old instrument-specific modes 0 and 6 are not ported.

## 3. Running pyrv

### 3.1 From a YAML configuration

```bash
pyrv run config.yaml
```

```yaml
input:
  setup: DATA/HD227424/HD227424_setup.txt
  line_list: DATA/HD227424/HD227424_line.lst
  data_dir: DATA/HD227424
  outdir: results/HD227424         # created if missing
  res_name: HD227424.res           # base name of the outputs
fit:
  nstar: 2
  use_err: true
  clean: 5
  rebin: true
  multi_start: true
  noise: epoch_line
  clip_sigma: 5
  overrides:
    - {match: "fwhm:HBETA:1", min: 1.0}
```

Relative paths in the file are taken relative to the configuration file. The keys of `fit:` are the fields of
`FitConfig` (section 4); an unknown key stops the run with a message.

### 3.2 RVmeas8-style command line

```bash
pyrv legacy --myobj HD227424 --base /path/to/CygOB3 --sb2 --default --noise line --multi-start
```

With `--myobj OBJ --base B`, pyrv reads `B/DATA/OBJ/OBJ_setup.txt`, `OBJ_line.lst` and the spectra in
`B/DATA/OBJ/`, and writes into `B/<outroot>/OBJ[_KEY]/` (`--outroot`, default `RES_py`; `--key` adds a suffix).
Without `--myobj`, give `--in-f`, `--line-list`, `--data-dir`, `--outdir`, `--res-f`.

| Option | Meaning |
|---|---|
| `--sb1` / `--sb2` | one or two stars (default SB1) |
| `--default` | shortcut for `--err --xclude --clean 5` and plots |
| `--err` | use error spectrum or S/N as sigma |
| `--xclude` | honour the per-epoch exclusion list |
| `--clean N` | drop windows with median S/N below N |
| `--xsmooth` | rebin with the `smooth` column |
| `--bin` | stack epochs by the `bin` column |
| `--dlam` | fit a wavelength offset per line |
| `--vrot` | rotation mode (section 9) |
| `--local-cont` | per-window continuum offset and slope |
| `--syncro-indiv` | tie widths of all lines of one star (in velocity) |
| `--syncro-both` | tie widths of all lines of both stars |
| `--dilution` | tie amplitudes of all lines of a star |
| `--noise {none,line,epoch_line}` | fitted error scale (section 7) |
| `--clip S` | outlier clipping at S robust sigmas (section 7) |
| `--auto-init`, `--multi-start` | starting velocities (section 8) |
| `--mcmc N` | per-epoch RV posteriors with N steps (section 11) |
| `--combofit INSTR` | also write the RVs as a combofit table and entry (section 12); with `--time-format`, `--time-reference`, `--time-scale`, `--target RA DEC`, `--combofit-errors` |
| `--voigt-param {sum_eta,components}` | Voigt parametrisation |
| `--legacy` | reproduce the IDL conventions (section 15) |
| `--ps`, `--pdf` | write the plots |
| `--ftol X` | convergence tolerance (default 1e-10) |

`pyrv legacy -h` prints the same list.

## 4. Configuration reference

All keys go in the `fit:` block of the YAML, or are arguments of `FitConfig(...)` in Python.

**Model**

| Key | Default | Meaning |
|---|---|---|
| `nstar` | 1 | 1 = SB1, 2 = SB2 |
| `vrot` | false | fit `v sin i` with a model profile instead of an analytic profile |
| `dlam` | false | one wavelength offset per line, relative to the first line with data |
| `local_cont` | false | continuum offset and slope per (epoch, line) window |
| `tie_width` | none | `none`, `per_star` (all lines of a star share one width, in velocity) or `both` (both stars, all lines) |
| `tie_ampl` | none | `none` or `per_star` (all lines of a star share the amplitude: constant dilution) |
| `legacy` | false | IDL width conventions, `c = 299792.5`, IDL equivalent widths, float32 rebinning |

**Data**

| Key | Default | Meaning |
|---|---|---|
| `use_err` | true | sigma from the error spectrum or S/N; false = sigma 1 (errors then come from the scatter) |
| `clean` | 0 | drop a window whose median flux/err is below this value |
| `xclude` | true | honour `xcl_list` of the setup file |
| `rebin` | false | apply the `smooth` boxcar factor (inverse-variance weighted) |
| `stack` | false | stack epochs with the same `bin` value |

**Rotation mode** (`vrot: true`)

| Key | Default | Meaning |
|---|---|---|
| `resolution` | none | instrumental resolving power R (Gaussian line-spread function) |
| `limb_darkening` | 0.3 | linear limb-darkening coefficient of the rotation kernel |
| `vmacro_kms` | 0 | fixed Gaussian macroturbulence (km/s) |
| `dv_kms` | 0.5 | velocity step of the template grid |
| `intrinsic.kind` | placeholder | `placeholder` (Gaussian) or `tlusty` |
| `intrinsic.grid_dir` | | TLUSTY directory (required for `tlusty`) |
| `intrinsic.teff`, `intrinsic.logg` | 35000/30000, 4.0 | per star |
| `intrinsic.vt` | auto | microturbulence tag in the file names |
| `intrinsic.medium` | air | `air` or `vacuum`, medium of the grid wavelengths |
| `intrinsic.placeholder_kms` | 5.0 | sigma of the placeholder Gaussian |

**Robustness and starting values**

| Key | Default | Meaning |
|---|---|---|
| `auto_init` | false | starting RVs from a grid search; ignores setup guesses |
| `multi_start` | false | fit from setup guesses and automatic ones, keep the lower chi2 |
| `init_fwhm_kms` | 0 | template width of the search (0 = per-line widths from the data) |
| `clip_sigma` | 0 | reject pixels beyond this many robust sigmas (0 = off) |
| `clip_side` | both | `both`, `up` (flux above model) or `down` |
| `clip_iter` | 3 | clipping and refitting iterations |
| `clip_max_frac` | 0.1 | never clip more than this fraction of a window |
| `noise` | none | `none`, `line` or `epoch_line`: fitted error scale |
| `noise_iter` | 4 | maximum re-weighting iterations |
| `voigt_param` | sum_eta | `sum_eta` or `components` |

**Optimiser**

| Key | Default | Meaning |
|---|---|---|
| `solver` | lm | `lm` (Levenberg-Marquardt, analytic Jacobian) or `trf` (scipy, finite differences) |
| `ftol`, `xtol`, `gtol` | 1e-10 | convergence tolerances |
| `max_nfev` | none | maximum number of model evaluations |
| `loss`, `f_scale` | linear, 1 | scipy robust loss (`soft_l1`, `huber`, `cauchy`); forces `trf` |

**Parameter defaults**

| Key | Default | Meaning |
|---|---|---|
| `rv_bounds` | (-300, 700) | allowed RV range, km/s |
| `init_ampl`, `init_width`, `init_widthl` | per model | starting amplitude, width (Å, or km/s for `v sin i`) and Lorentzian width, one value per star |
| `dlam_bounds` | (-5, 5) | range of the line offsets, Å |
| `overrides` | none | list of per-parameter rules, section 5 |
| `plot` | true | write the PDF plots |

## 5. Parameters and overrides

Every parameter has a name; the free ones are fitted.

| Name | Meaning | Default bounds |
|---|---|---|
| `rv:EPOCH:s` | RV of star `s` (1 or 2) at the epoch labelled `EPOCH`, km/s | `rv_bounds` |
| `ampl:LINE:s` | amplitude (depth) | 0 to 1 (0 to 5 in `vrot` mode) |
| `fwhm:LINE:s` | FWHM in Å; for V lines with `sum_eta` it is f_G + f_L | 0.001 to 100 |
| `eta:LINE:s` | Lorentzian fraction f_L / (f_G + f_L) of a V line | 0 to 1 |
| `fwhm_l:LINE:s` | Lorentzian FWHM of a V line when `voigt_param: components` | 0.0001 to 100 |
| `vsini:LINE:s` | rotation velocity (`vrot` mode), km/s | 10 to 600 |
| `dlam:LINE` | wavelength offset of a line (`dlam`), Å | `dlam_bounds` |
| `cont_off:EPOCH:LINE`, `cont_slope:EPOCH:LINE` | local continuum (`local_cont`) | 0.9 to 1.1; −0.1 to 0.1 |

Two columns of `*.params.csv` list all names.

Rules in `overrides` are applied in order. Each has a `match` (a glob pattern on the names) and any of:

```yaml
overrides:
  - {match: "fwhm:HBETA:1", min: 1.0}                 # change a bound
  - {match: "ampl:HEII4541:2", fixed: true, value: 0.0}   # fix a parameter at a value
  - {match: "rv:*:2", min: -150, max: 250}            # all secondary RVs
  - {match: "fwhm:HEI4120:1", tie: "fwhm:HEI4026:1", factor: 1.0}   # tie to a master, times factor
```

A rule that matches nothing is an error, which catches typos. Ties are in the raw parameter units (Å for widths),
unlike `tie_width`, which ties in velocity.

## 6. Choosing a model

* **SB1** (`nstar: 1`): no star-2 parameters. **SB2** (`nstar: 2`): both stars, each with its own profile
  parameters and its own RV per epoch.
* **Profile**: G, L or V per line in the line list. Balmer and strongly Stark-broadened lines usually need L or V;
  most metal and He I lines are fine with G. For V lines the default parametrisation (`sum_eta`) keeps the fit
  stable when a line is Lorentz-dominated: `eta` then sits near 1 and is reported as `(pegged)` without inflating
  other errors.
* **Synchronised rotation**: `tie_width: per_star` forces all lines of a star to have the same velocity width.
  `both` also ties the two stars (e.g. twins).
* **Dilution**: `tie_ampl: per_star` assumes the line depths scale together, i.e. a constant light ratio.
* **Line-to-line offsets** (blends, wrong rest wavelengths, convective shifts): `dlam: true` fits one offset per
  line; the first line with data is the reference, so the absolute RV zero-point is that line's.
* **Local continuum**: `local_cont: true` adds two parameters per window; use it for poorly normalised spectra,
  at the cost of many more parameters.
* **Emission lines**: `E` in the line list, per star.

## 7. Errors, noise model and outliers

### 7.1 Which error to quote

pyrv writes two errors per RV:

* `err`: formal error from (J^T J)^-1 with the sigmas as given;
* `err_scaled`: the formal error times sqrt(chi2_red).

If `use_err` is true and the S/N estimates are good, chi2_red is near 1 and the two agree. In practice they are
not: on HD227680 the true scatter is 2.3 times the assumed one, and rebinned pixels are correlated. If `use_err`
is false, only the scaled error is meaningful, and the report uses it.

### 7.2 Noise model (`noise`)

* `noise: line` fits one multiplicative error scale per line.
* `noise: epoch_line` fits one per window (line and epoch).

The scales are found by iterated maximum-likelihood re-weighting (`noise_iter`) and written to
`*.noise.csv`. Afterwards chi2_red is 1 by construction and the errors are honest. The weights of the lines also
change, since a noisier line counts for less; RVs can move by about one formal error. The report prints
`chi2 with the original sigmas`, which is the number to use when comparing different fits.

Use `epoch_line` for data with varying quality (several instruments, different S/N), `line` for homogeneous data.

### 7.3 Clipping (`clip_sigma`)

Pixels farther than `clip_sigma` robust sigmas (median absolute deviation) from the model are rejected, the fit
is repeated, up to `clip_iter` times. A cap (`clip_max_frac`, 10 percent) stops a bad model from eating a window.
Rejected pixels are written to `*.clipped.csv` and marked with red crosses in the plots. Typical value: 5.
`clip_side: up` rejects only flux above the model, which is the right choice for cosmic rays in absorption
lines.

### 7.4 Pegged and poorly constrained parameters

A parameter within 0.5 percent of its allowed range of a bound is "pegged": it is excluded from the covariance so
that it cannot corrupt the other errors, and flagged `(pegged)` in the report. A parameter whose scaled error is
more than 25 percent of its range is flagged "poorly constrained". Both appear in `*.params.csv`. Fix them
with an override or choose a simpler profile.

## 8. Starting velocities

The fit starts from the `v1_guess` and `v2_guess` columns. For SB2 data, wrong or inconsistently labelled guesses
(star 1 and 2 swapped between epochs) are the most common cause of a bad fit.

* `auto_init: true` estimates RVs from the data, ignoring the setup guesses. For every epoch it stacks the
  windows, fits two Gaussian templates (width from the data, separately for each line) over a grid of trial
  velocities with analytic amplitudes, and then labels the stars so that all epochs lie on one straight line
  v2 = α + β v1 with β < 0, as any Keplerian SB2 does.
* `multi_start: true` fits from the setup guesses and from the automatic ones and keeps the fit with the lower
  chi2 (computed with the original sigmas). **This is the recommended setting for SB2.**

The automatic search is reliable for well-separated components. For strongly blended epochs it sets v2 = v1 and
reports them as single-component; the fit then separates them.

## 9. Rotation mode with model atmospheres

With `vrot: true`, the profile of each line is a model profile, convolved with a rotation kernel (Gray; linear
limb darkening), an instrumental Gaussian (`resolution`) and optional macroturbulence (`vmacro_kms`). The fitted
shape parameter is `vsini:LINE:s`; `ampl` is the depth scale.

* `intrinsic.kind: placeholder`: the intrinsic profile is a narrow Gaussian (`placeholder_kms`). Use it to measure
  an effective broadening without a model.
* `intrinsic.kind: tlusty`: profiles interpolated bilinearly in (Teff, log g) from a TLUSTY grid directory.
  Choose `teff` and `logg` for each star yourself; they are not fitted. Wavelengths of the TLUSTY OSTAR2002 and
  BSTAR2006 grids are in air.

```yaml
fit:
  nstar: 1
  vrot: true
  tie_width: per_star          # one vsini per star, common to all lines
  tie_ampl: per_star
  resolution: 85000
  intrinsic:
    kind: tlusty
    grid_dir: /path/to/ATM_MODELS/TLUSTY/BSTAR2006-MW
    teff: [25000]
    logg: [3.5]
```

The Voigt parametrisation is not used in this mode. See `examples/HD227680_vrot_tlusty.yaml`.

## 10. Output files

For `res_name: OBJ.res` in `outdir`:

| File | Content |
|---|---|
| `OBJ.res` | text report in the RVmeas style: per-epoch RVs with errors, weighted means and variability tests (chi2 and 1−P), profile parameters and equivalent widths per line, warnings |
| `OBJ.res.rv.csv` | `epoch, hjd, rv1, rv1_err, rv1_err_scaled[, rv2, ...]` |
| `OBJ.res.params.csv` | every parameter: `name, value, err, err_scaled, unit, free, tied_to, pegged, poorly_constrained` |
| `OBJ.res.noise.csv` | error scale per line and epoch (when `noise` is on) |
| `OBJ.res.clipped.csv` | rejected pixels (when `clip_sigma` is on): line, epoch, wavelength, flux, residual, robust z |
| `OBJ.res.rvpost.csv` | RV posteriors (with `--mcmc`) |
| `OBJ.res.combofit.csv`, `OBJ.res.combofit.yaml` | RVs as a combofit table and its configuration entry (with `--combofit`, section 12) |
| `<LINE>.pdf` | one multi-page PDF per line: data (black), total model (red), star components, rest wavelength (dotted), clipped pixels |

The report header gives chi2, degrees of freedom (real pixels only), chi2_red, and the number of free parameters.
For SB2, "VARIABLE" marks a star whose RVs are inconsistent with a constant at the 1e-4 level.

## 11. Posteriors with MCMC

```bash
pyrv legacy --myobj HD227424 --base ... --sb2 --default --mcmc 3000
```

This samples the RVs of each epoch with an affine-invariant ensemble sampler (Goodman and Weare stretch move,
implemented in pyrv) while holding the profile parameters at their best-fit values. The result is
`*.rvpost.csv` with median, 16th and 84th percentiles, standard deviation, the formal scaled error for comparison,
the autocorrelation time and the effective sample size. On well-separated SB2 data the posterior width matches the
scaled error; for blended epochs it is wider and non-Gaussian, which is when the 16/84 percentiles are the better
description.

Any parameter subset can be sampled from Python:

```python
from pyrv.mcmc import sample_posterior
post = sample_posterior(res, ["ampl:*", "rv:60797*"], nsteps=3000)
print(post.names, post.median, post.std, post.ess)
```

Cost is `nsteps × nwalkers` full-model evaluations, so keep the subset small.

## 12. Exporting to combofit

[combofit](https://github.com/hsana/combofit) fits orbits to radial velocities (with astrometry, light curves and
more). pyrv writes its RVs in the layout combofit reads as `kind: pairs`: one row per epoch with both stars.

```bash
pyrv legacy --myobj HD227424 --base /path/to/CygOB3 --sb2 --default --noise epoch_line \
      --combofit HERMES --time-reference heliocentric --time-scale utc --target 307.5 41.3 --time-format mjd
```

This adds two files next to the report:

* `OBJ.res.combofit.csv`: `t, rv1, err1, rv2, err2, cov12, epoch`
* `OBJ.res.combofit.yaml`: the entry to paste under `data:` in the combofit configuration

```yaml
  - type: rv
    kind: pairs
    file: HD227424.res.combofit.csv
    instrument: HERMES                 # its systemic velocity will be HERMES.gamma
    orbit: AB
    columns: {t: t, rv1: rv1, err1: err1, rv2: rv2, err2: err2, cov12: cov12}
    time: {format: mjd, scale: utc, reference: heliocentric, target: [307.5, 41.3]}
    jitter: true
```

What the table contains:

* **Errors** are the scaled errors by default (formal error times sqrt(chi2_red)); `--combofit-errors formal` writes
  the unscaled ones. With a noise model (`--noise`), chi2_red is 1 and the two are the same.
* **`cov12`** (km²/s²) is the covariance between the star-1 and star-2 velocities of the same spectrum, taken from
  the fit's covariance matrix and scaled like the errors. combofit whitens each pair with it. It is empty where it
  is undefined (an RV at a bound, or tied).
* **SB1**: `rv2`, `err2` are `nan`; combofit treats the epoch as primary only.
* **Time**: the epoch times are written as pyrv read them, because pyrv does not know what they are. Tell combofit
  with `--time-format` (`jd`, `mjd`, `rjd`, ...), `--time-reference` (`barycentric` for BJD, `heliocentric` for HJD)
  and `--time-scale` (`tdb`, `utc`). The format is guessed if not given (`jd` above 2e6, else `mjd`; the entry then
  carries a comment, and a reduced JD differs from an MJD by half a day, so say `rjd` yourself). Heliocentric times
  need `--target RA DEC` in degrees so that combofit can convert to BJD_TDB; without it, the entry asks you to add
  it. **Check this block before trusting an orbit: a wrong time format shifts every epoch.**
* **Instrument label** (the argument of `--combofit`): one label per spectrograph. Give each instrument its own pyrv
  run and entry, so that combofit fits a separate γ and jitter for each.

From a YAML configuration, add to the file:

```yaml
output:
  combofit: {instrument: HERMES, time_format: mjd, time_reference: heliocentric, time_scale: utc, target: [307.5, 41.3]}
```

From Python: `from pyrv.results import export_combofit; export_combofit(res, "rv.csv", instrument="HERMES", yaml_file="rv.yaml", ...)`.

pyrv's line-to-line offsets (`dlam`) stay inside the pyrv fit; combofit sees only the final RVs. The error bars
describe the line-fit noise only, so keep `jitter: true` in combofit to absorb epoch-to-epoch systematics.

## 13. Python API

```python
from pyrv import FitConfig, run_fit

cfg = FitConfig(nstar=2, clean=5, rebin=True, multi_start=True, noise="epoch_line", clip_sigma=5,
                overrides=[{"match": "fwhm:HBETA:1", "min": 1.0}])
res = run_fit("obj_setup.txt", "obj_line.lst", cfg, data_dir="DATA/obj", outdir="results/obj", res_name="obj.res")
```

`res` is a `FitResult`:

| Attribute | Content |
|---|---|
| `res.chi2`, `res.dof`, `res.chi2_red` | fit statistics (`chi2_unscaled` with the original sigmas when `noise` is on) |
| `res.p`, `res.perr`, `res.perr_scaled` | all parameter values and errors |
| `res.at_bound`, `res.poorly` | flags per parameter |
| `res.noise_scale`, `res.clipped` | error scales and rejected pixels |
| `res.model` | the `Model`, with `res.model.pset.params` holding the names |

```python
from pyrv.results import rv_table
labels, hjd, rv, err, err_scaled = rv_table(res)        # arrays (nepoch, nstar)
```

Fits without writing any file: omit `outdir`.

## 14. Recipes

**Standard SB2 run, robust:**

```yaml
fit: {nstar: 2, use_err: true, clean: 5, rebin: true, multi_start: true, noise: epoch_line, clip_sigma: 5}
```

**SB1 with a Balmer line whose width must not collapse** (the name must exist: with the default `sum_eta`, Voigt lines have `fwhm` and `eta`; `fwhm_l` exists only with `voigt_param: components`):

```yaml
fit:
  nstar: 1
  overrides: [{match: "fwhm:HBETA:1", min: 1.0}]
```

**Twins with the same rotation:** `tie_width: both`, `tie_ampl: none`.

**Systematic offsets between lines:** `dlam: true`; inspect `dlam:*` in `*.params.csv`. Offsets of a few
hundredths of Å are typical; larger ones suggest a wrong rest wavelength or a blend.

**Quick look at a new object:** `rebin: true`, `solver: lm` (default), `multi_start: false`, no noise model, no plots
(`plot: false`).

**Exclude one line in one epoch:** put its name in the `xcl_list` column of that epoch, or use `clip_sigma`.

**Compare two configurations:** use `chi2_unscaled` (printed as `chi2 with the original sigmas`) and the number of
free parameters; do not compare reduced chi2 between runs with different noise models.

## 15. Comparing with IDL

`--legacy` (or `legacy: true`) reproduces the IDL conventions: the widths of the profiles, `c = 299792.5`,
`σ = FWHM/2.3548`, IDL's equivalent widths and its float32 rebinning. With it, the Python model at the IDL
best-fit parameters agrees with IDL pixel by pixel. To check on your own data:

```bash
python tools/make_idl_dump.py /path/RVmeas8.pro /path/RVmeas8_dump.pro
```

In IDL, from the object folder, without `/show /ps /pdf /preview`:

```idl
RVmeas8_dump,/err,/xclude,/clean,/hjd,myobj="HD227680",/sb1,/xsmooth,key='DUMP'
```

This writes `RES/HD227680_DUMP/idl_dump.txt`. Then:

```python
from pyrv import FitConfig
from pyrv.legacy_idl import compare_dump
compare_dump("RES/HD227680_DUMP/idl_dump.txt", "DATA/HD227680/HD227680_setup.txt",
             "DATA/HD227680/HD227680_line.lst", FitConfig(nstar=1, clean=1, rebin=True, legacy=True),
             data_dir="DATA/HD227680")
```

The result reports the number of windows and pixels compared and the largest model difference (it should be a
small fraction of the noise), and the chi2 of Python and IDL at the same parameters. Match the options of the IDL
call in `FitConfig`.

Differences you should expect without `--legacy`: other width conventions, honest degrees of freedom, different
Voigt parametrisation, and lines without data dropped. See the README.

## 16. Performance

Example: SB2, 16 epochs, 14 lines, 96 free parameters, 94 000 pixels.

| Setting | Time |
|---|---|
| scipy TRF, finite differences | about 7 min |
| `solver: lm` (default), tolerance 1e-10 | 60 s |
| `solver: lm`, `ftol` 1e-8 | 20 s |
| `solver: lm` with `noise: epoch_line` | 13 s |

Rules of thumb: `rebin: true` reduces the pixel count; `ftol: 1e-8` is enough for exploratory work; `multi_start`
doubles the time; MCMC cost scales with `nsteps × nwalkers`; plots take a few seconds per line.

## 17. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| RVs of star 1 and 2 swapped at some epochs | inconsistent starting guesses. Use `multi_start: true`, or fix the guesses. |
| High chi2, one star's RVs wander | secondary too weak or blended: fix `ampl:*:2` for the weak lines, use `tie_ampl: per_star`, widen `rv_bounds` only if needed. |
| Warning `pegged` on `eta` | the line is Lorentz-dominated. Fine; or choose `L` in the line list. |
| `override ... matches no parameter` | typo in the glob pattern or the line name; check `*.params.csv` for the exact names. |
| Warning `skipping line (...)` | bad row in the line list; the warning gives file and line number. |
| `fewer data points than free parameters` | too few valid pixels: relax `clean`, drop `local_cont`, check the exclusion list. |
| RVs offset by about 80 km/s with a TLUSTY grid | wrong medium. TLUSTY OSTAR/BSTAR wavelengths are in air (`intrinsic.medium: air`). |
| chi2_red much larger than 1 | assumed errors too small. Use `noise: epoch_line`; check normalisation. |
| Many pixels clipped | model is wrong for that line (blend, wrong profile type). Do not raise `clip_sigma` to hide it. |
| Differences from IDL in chi2_red | IDL counted padding pixels in the degrees of freedom. Compare chi2, not chi2_red. |

For anything else, run with the smallest dataset that shows the problem and look at `*.res` and the per-line PDFs
first: a wrong line window or a missing continuum normalisation is visible there immediately.
