"""The app's Julia project, which the scripts in julia/ run in.

It follows the package at its master branch, the one the app documents: CI installs it
there, every day too, and so finds when a change to the package breaks the app; a daily
workflow writes again what the app reads of the package, and opens a pull request with it.
"""

import sys
import tomllib
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import feedback
from test_model_equations import distinct_symbols

PROJECT = tomllib.loads((APP / "julia" / "Project.toml").read_text())
#: The package's UUID, from its own Project.toml.
UUID = "dd2251d0-93a7-489a-a68a-c691db4cf20f"
PACKAGE = "https://github.com/Yuvraj2710/IncompressibleCFD"


def test_the_project_takes_the_package_at_its_master_branch():
    # SpecialFunctions is for the package's helpers of the capillary wave
    assert PROJECT["deps"] == {"IncompressibleCFD": UUID,
                               "SpecialFunctions": "276daf66-3868-5448-9aa4-cd146d93841b"}
    assert PROJECT["sources"]["IncompressibleCFD"] == {"url": PACKAGE, "rev": "master"}
    assert feedback.REPOSITORY.removesuffix("-app") == PACKAGE


def test_the_project_needs_a_julia_that_reads_its_sources():
    major, minor = map(int, PROJECT["compat"]["julia"].split(".")[:2])
    assert (major, minor) >= (1, 11)


def test_the_manifest_stays_out_of_git_so_each_install_takes_the_newest_commit():
    ignored = (APP / ".gitignore").read_text().splitlines()
    assert "julia/Manifest.toml" in ignored


def test_the_references_the_julia_job_checks_are_those_of_the_symbols():
    # CI's Julia job checks each against the package (julia/check_references.jl). To write
    # the file anew: the references of distinct_symbols(), sorted, one a line.
    listed = (APP / "julia" / "references.txt").read_text().splitlines()
    assert listed == sorted({symbol.julia for symbol in distinct_symbols() if symbol.julia})


def test_ci_checks_the_references_and_that_the_check_can_fail():
    workflow = (APP / ".github" / "workflows" / "ci.yml").read_text()
    assert "julia --project=julia julia/check_references.jl julia/references.txt" in workflow
    assert "! julia --project=julia julia/check_references.jl nothing.txt" in workflow


def test_a_daily_workflow_writes_the_dump_and_the_fast_results_again():
    # Each only where its check fails, so that results the package leaves alone keep their
    # digits; then a pull request, on whose branch the workflow starts CI, which CI's
    # workflow must take, as a pull request opened with a workflow's own token starts none
    follow = (APP / ".github" / "workflows" / "follow.yml").read_text()
    assert "\n  schedule:\n" in follow
    for check, write in (("julia/dump_api.jl check", "julia/dump_api.jl"),
                         ("julia/results/check.jl", "julia/results/run.jl fast")):
        assert f"julia --project=julia {check} || julia --project=julia {write}\n" in follow
    assert 'gh pr create --base "$GITHUB_REF_NAME" --head "$BRANCH"' in follow
    assert 'gh workflow run ci.yml --ref "$BRANCH"' in follow
    ci = (APP / ".github" / "workflows" / "ci.yml").read_text()
    assert "\n  workflow_dispatch:\n" in ci
