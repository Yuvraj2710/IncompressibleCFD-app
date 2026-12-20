# IncompressibleCFD-app

[![CI](https://github.com/Yuvraj2710/IncompressibleCFD-app/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuvraj2710/IncompressibleCFD-app/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Yuvraj2710/IncompressibleCFD-app/graph/badge.svg)](https://codecov.io/gh/Yuvraj2710/IncompressibleCFD-app)

The app of [IncompressibleCFD.jl][package], the Julia framework for 2D incompressible
flow. It runs in the browser at **https://yuvraj2710.github.io/IncompressibleCFD-app/**;
the first visit takes a while, as the browser loads Python.

The **Getting started** page explains what the package solves and how to install and
run it. The solver is Julia, which does not run in the browser: the pages that show
its results will show results worked out beforehand.

## Running it locally

```sh
git clone https://github.com/Yuvraj2710/IncompressibleCFD-app.git
cd IncompressibleCFD-app
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run streamlit_app.py --server.address localhost
```

## Tests

```sh
.venv/bin/pip install pytest pytest-cov
.venv/bin/python -m pytest tests --cov
```

`test_app.py` drives the pages through Streamlit's testing API, `test_app_site.py`
reads back the static build, `test_theme.py` checks the contrast of the theme's
colours, and `test_feedback.py` the links to the app's issues. CI sends the coverage to
Codecov, which checks each pull request: the coverage of the whole app may not fall by
more than 1%, and 90% of the lines a pull request adds or changes have to be covered
(`codecov.yml`).

## The site

`build_site.py` builds the app into a static site that runs it with
[stlite](https://github.com/whitphx/stlite), Streamlit on Pyodide:

```sh
.venv/bin/python build_site.py site
.venv/bin/python -m http.server --directory site
```

A push to `main` builds the site in CI and publishes it to GitHub Pages.

[package]: https://github.com/Yuvraj2710/IncompressibleCFD
