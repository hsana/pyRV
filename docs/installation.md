# Installation

pyrv is a pure-Python package (numpy, scipy, astropy, matplotlib, pyyaml). It needs Python 3.9 or newer; 3.12 is
what it was developed and tested with. No compiler is required.

## 1. Create an environment

### micromamba / conda / mamba (recommended)

```bash
micromamba create -n pyrv -c conda-forge python=3.12 numpy scipy astropy matplotlib pyyaml pytest
micromamba activate pyrv
```

With conda or mamba, replace `micromamba` by `conda` or `mamba`.

### venv + pip

```bash
python3 -m venv ~/venvs/pyrv
source ~/venvs/pyrv/bin/activate
```

The dependencies are installed automatically by the next step.

## 2. Install pyrv

From the top of the repository (the folder that contains `pyproject.toml`):

```bash
cd /path/to/pyRV
python -m pip install -e .
```

`-e` is an editable install: changes to the source take effect immediately, which is what you want while the code
is still evolving. Add the test dependency with `python -m pip install -e ".[test]"` if you used the venv route.

Without installing, you can also run from the repository folder with `export PYTHONPATH=/path/to/pyRV` and
`python -m pyrv ...`.

## 3. Check the installation

```bash
pyrv legacy -h          # lists the command-line options
pytest -q               # runs the 45 tests, about a minute
```

All tests should pass. They use synthetic data and do not need any of your spectra.

## 4. First run on real data

```bash
pyrv run examples/HD227680_analytic.yaml
```

The example configurations contain absolute paths to the CygOB3 data on the author's machine. Edit the `input:`
block (`setup`, `line_list`, `data_dir`, `outdir`) to match your own files.

## Optional data

* **Model atmospheres** for `vrot` mode with `intrinsic.kind: tlusty`: a directory of TLUSTY OSTAR2002 or
  BSTAR2006 spectra (`*.vis.7` and the continuum `*.vis.17`). Pass it as `intrinsic.grid_dir`. Not needed for the
  analytic profiles.
* **IDL** is only needed for the regression test against `RVmeas8.pro` (user manual, "Comparing with IDL").

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `No module named pyrv` | The environment is not active, or pyrv is not installed in it. Run `micromamba activate pyrv`, then `python -m pip install -e .` again. Check with `python -c "import pyrv; print(pyrv.__file__)"`. |
| `pyrv: command not found` | The console script lives in the active environment's `bin/`. Activate the environment, or use `python -m pyrv`. |
| Plots are not written or a display error appears | pyrv uses the non-interactive Agg backend and needs no display. Make sure `matplotlib` is installed; set `plot: false` to skip the PDFs. |
| `unknown config keys: ...` | A key in the `fit:` block of the YAML is misspelt. The error lists the offending names; the valid ones are in the user manual, section "Configuration reference". |
| Fit takes minutes | Check the number of free parameters and pixels printed at the start. `rebin: true` and the default `solver: lm` are the main speed levers; see "Performance". |
| Apple Silicon | Use a native arm64 conda or micromamba. Rosetta builds work but are slower. |

## Updating

```bash
cd /path/to/pyRV && git pull && python -m pip install -e .
```
