# IncompressibleCFD-app

[![CI](https://github.com/Yuvraj2710/IncompressibleCFD-app/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuvraj2710/IncompressibleCFD-app/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Yuvraj2710/IncompressibleCFD-app/graph/badge.svg)](https://codecov.io/gh/Yuvraj2710/IncompressibleCFD-app)

The app of [IncompressibleCFD.jl][package], the Julia framework for 2D incompressible
flow. It runs in the browser at **https://yuvraj2710.github.io/IncompressibleCFD-app/**;
the first visit takes a while, as the browser loads Python.

The **Getting started** page explains what the package solves and how to install and run
it. The **Model equations** page sets out the equations the package solves for a setup
picked in the sidebar, a lid-driven cavity with a condition on each side, of a constant or
varying viscosity and density, that may carry one or two scalars, each passive or buoyant,
or be turbulent, closed by the k-ε model with wall functions or a model that resolves the
viscous sublayer: a low-Reynolds-number k-ε model, a k-ω model or Spalart–Allmaras; or one
of the package's own problems, the backward-facing step, the differentially heated cavity,
laminar or turbulent, Rayleigh–Bénard convection, the turbulent channel and
backward-facing step, and two immiscible fluids, told apart by a phase field, a volume
fraction or a conservative level set: the static drop, of one fluid or two, the capillary wave, the rising bubble, the
Rayleigh–Taylor instability and the dam break, on uniform or stretched cells, discretized by MAC2, with central,
blended or TVD-limited convection, by MAC4 or by the DGSEM, and stepped in time by Euler,
AB2, RK3 or RK3CN, with each symbol's Julia keyword, field or method, and downloads them
as LaTeX, as a PDF that the browser makes, or as the Julia script that runs the setup, and
saves the setup as a JSON file that it opens again; each Julia name of its symbols opens
its entry in the **API reference**, which shows each name the package exports, with its
documentation, the signatures and keywords of its methods and a type's fields, and
searches them. The
**Verification** page shows the observed orders of MAC2, MAC4 and the DGSEM in space, and
of each time scheme on each of them, against the package's manufactured solutions, and of
MAC2 and the DGSEM on seven flows with exact solutions, with the errors in L∞, and of
MAC2 with each turbulence model, and a buoyant scalar, against its manufactured fields. The
**Lid-driven cavity** page of the validation gallery sets the package's centreline
profiles against Ghia, Ghia & Shin (1982) at Re = 100 and Botella & Peyret (1998) at Re =
1000, with their errors in L∞ and the order at which they fall. The **Backward-facing
step** page sets the eddies of Gartling's (1990) step at Re = 800, on MAC2 and the DGSEM,
against his and three independent studies, and its profiles against Erturk (2008). The
**Natural and mixed convection** page sets the differentially heated cavity against de
Vahl Davis (1983), Hortmann et al. (1990) and Le Quéré (1991), the onset of
Rayleigh–Bénard convection against the linear theory and the box heated from below against
Ouertatani et al. (2008), the cavity with a hot lid against Iwatsu et al. (1993) and two
later studies, and the oscillating flow of the 8:1 tall cavity against Christon, Gresho &
Sutton (2002). The **Non-Newtonian fluids** page sets the cavity filled with a Bingham
plastic against Syrakos, Georgiou & Alexandrou (2013, 2014), and with power-law fluids
against Neofytou (2005) and Li et al. (2014), with the errors in L∞. The **Turbulent
flows** page sets the turbulent channel's profiles against the DNS: with the k-ε model's
wall functions against Lee & Moser (2015), the log law and Dean's (1978) correlation, and
with the models that resolve the viscous sublayer against Moser, Kim & Mansour (1999) and
Lee & Moser, and Driver & Seegmiller's (1985) backward-facing step with the k-ε model on
three grids against their measurements: the boundary layer ahead of the step, the
profiles, the skin friction and the reattachment, and the self-similar mixing layer and
plane jet with four models against the spreading rates NASA TM 110446 recommends and its
own similarity solutions, and Betts & Bokhari's (2000) turbulent tall cavity with the
models that resolve the viscous sublayer: their profiles and Nusselt numbers, and what the
measurements, which are licensed CC BY-NC-SA 4.0 and not reproduced, make of them. The
**Two-phase flows** page sets a drop at rest with a phase field, a volume fraction and a
conservative level set against Laplace's law, with its spurious currents, and a capillary
wave against Prosperetti's (1981) solution. The solver is Julia, which does not run in the browser: the gallery shows results worked out beforehand (see
Precomputed results). Where the app runs locally, the **Run a simulation** page runs the
setup of the model equations page with the package, on a coarse grid, through juliacall,
charts its residual after each step, sets the cavity's centreline profiles against their
references, maps the run's speed, pressure and scalars, and charts each scalar's gradient
and the shear stress along the walls; it also runs the verification page's convergence
studies on coarser grids, and two of the gallery's benchmarks on grids no finer than its
coarsest. The site leaves it out.

## Running it locally

```sh
git clone https://github.com/Yuvraj2710/IncompressibleCFD-app.git
cd IncompressibleCFD-app
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run streamlit_app.py --server.address localhost
```

The **Run a simulation** page needs juliacall, which runs Julia from Python:
`requirements-local.txt` adds it to `requirements.txt`.

```sh
.venv/bin/pip install -r requirements-local.txt
```

The first run installs the package at its master branch into juliacall's own Julia
environment, `.venv/julia_env`, which takes a few minutes. juliacall keeps that commit, so
the first run after the app starts updates the package where its master has moved on, as
GitHub's API says, and runs what it holds where GitHub is out of reach. Where juliaup is
installed, juliacall runs the newest Julia release, which it adds through juliaup;
elsewhere it runs the Julia on the PATH, or one it installs itself.

## Tests

```sh
.venv/bin/pip install pytest pytest-cov pytest-xdist
.venv/bin/python -m pytest -n auto tests --cov
```

`-n auto` runs the tests in parallel, a worker for each core, as CI does; leave it out to
run them one after another.

`test_model_equations.py` checks the equations of every setup the model equations page
offers, and compiles their LaTeX when pdflatex is installed; `test_julia_script.py`
checks the Julia script of each, and of each convergence study and benchmark of the run
page, which Julia parses where it is installed; `test_app.py`
drives the pages through Streamlit's testing API, `test_app_site.py` reads back the
static build, `test_theme.py` checks the contrast of the theme's colours,
`test_feedback.py` the links to the app's issues, `test_changelog.py` the form of the
changelog, which the Release workflow reads, `test_results.py` the precomputed
results, and `test_validation.py` how the gallery reads them, scoring the profiles again
to find the errors Julia wrote and checking each benchmark's results, and the orders of
the verification, against the package's findings; `test_api.py` checks the dump of the
package's API and how the API reference reads and searches it; and `test_live_run.py`
runs a coarse cavity in Julia, and the run page with it, where juliacall is installed, as
it is in CI's Julia job. CI sends the coverage to Codecov, which checks each pull request:
the coverage of the whole app may not fall by more than 1%, and 90% of the lines a pull
request adds or changes have to be covered (`codecov.yml`).

## The Julia project

`julia/` is the app's Julia project, in which its Julia scripts run. It takes the package
at its master branch, the one the app documents, and leaves its Manifest.toml out of
git, so that each install takes the newest commit; CI installs it every day too, to find
when a change to the package breaks the app. It needs Julia 1.11 or later:

```sh
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
```

Each symbol of the model equations names the Julia keyword, field or method that sets
it. `julia/references.txt` lists them, and `test_julia_project.py` keeps the list in step
with the symbols; CI checks each against the package, and fails on one that names
nothing in it:

```sh
julia --project=julia julia/check_references.jl julia/references.txt
```

CI runs the Julia scripts of the setups on a coarse grid, for a few steps: those of the
examples, and enough others that between them they hold every line any script has. Each
script defines a problem type of its own, which Julia compiles anew, so the thousands of
distinct scripts would take an hour:

```sh
python julia/write_scripts.py scripts
julia --project=julia julia/run_scripts.jl scripts
```

`julia/dump_api.jl` writes the package's exported names to `data/api.json`: each name's
kind, its documentation, the signatures and keywords of its methods, and a type's fields.
The package documents its names with the comment above each definition rather than with
docstrings, so a name's documentation is its docstring where it has one, and otherwise
that comment. The dump holds no file or line, so it changes only with the documentation
or the interface; CI checks that it is current, so that a change to either asks for it
to be written again:

```sh
julia --project=julia julia/dump_api.jl          # writes data/api.json
julia --project=julia julia/dump_api.jl check    # fails if it is not current
```

## Precomputed results

The solver does not run in the browser, so the results of the package's benchmarks are
worked out beforehand, by the scripts in `julia/results/`, and committed in `data/` with
the reference tables they are compared with. `data/manifest.toml` records which script
wrote each, the SHA-256 of the script and of `common.jl`, which all share, and the
package's version. The scripts in
`julia/results/fast/` take seconds; those in `julia/results/slow/` take longer and are
run by hand:

```sh
julia --project=julia julia/results/run.jl fast
julia --project=julia julia/results/run.jl slow
```

CI runs the fast scripts again and checks that they write the committed results to within
rounding, and that every result was written by its script as it stands, a fast one by the
package's current version and a slow one by it or an earlier one, so that a change to a
script, or to the package for the fast ones, asks for its results to be run again:

```sh
julia --project=julia julia/results/check.jl
```

The Follow the package workflow (`.github/workflows/follow.yml`) runs daily: where the
package's newest master has changed the dump or the fast results, it writes them again and
opens a pull request with them, on whose branch, `follow-package`, it starts CI, as a pull
request opened with a workflow's own token starts none. While that branch is there, it opens
no other. The slow results stay to be run by hand, and
keep the version they ran until their scripts change. A workflow may open a pull request only where the
repository allows it, in its settings: Actions, General, Workflow permissions.

## The site

`build_site.py` builds the app into a static site that runs it with
[stlite](https://github.com/whitphx/stlite), Streamlit on Pyodide:

```sh
.venv/bin/python build_site.py site
.venv/bin/python -m http.server --directory site
```

The site starts without matplotlib, which only the PDF of the model equations takes: the
page installs it when a PDF is first asked for, so that a first visit fetches 8 MB less, a
quarter of what it would. A push to `main` builds the site in CI and publishes it to GitHub
Pages.

## Releases

[CHANGELOG.md](CHANGELOG.md) lists what each release adds and changes. Each pull request adds
its changes under Unreleased; a release is a pull request that moves them under a heading for
the new version, with the date. Once it is merged and CI passes on `main`, the Release
workflow tags the commit and publishes the version's section as a GitHub release.

## License

GPL-3.0-or-later; see [LICENSE](LICENSE).

[package]: https://github.com/Yuvraj2710/IncompressibleCFD
