"""The app's Julia project, which the scripts in julia/ run in.

It follows the package at its master branch, the one the app documents: CI installs it
there, every day too, and so finds when a change to the package breaks the app.
"""

import sys
import tomllib
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import feedback

PROJECT = tomllib.loads((APP / "julia" / "Project.toml").read_text())
#: The package's UUID, from its own Project.toml.
UUID = "dd2251d0-93a7-489a-a68a-c691db4cf20f"
PACKAGE = "https://github.com/Yuvraj2710/IncompressibleCFD"


def test_the_project_takes_the_package_at_its_master_branch():
    assert PROJECT["deps"] == {"IncompressibleCFD": UUID}
    assert PROJECT["sources"]["IncompressibleCFD"] == {"url": PACKAGE, "rev": "master"}
    assert feedback.REPOSITORY.removesuffix("-app") == PACKAGE


def test_the_project_needs_a_julia_that_reads_its_sources():
    major, minor = map(int, PROJECT["compat"]["julia"].split(".")[:2])
    assert (major, minor) >= (1, 11)


def test_the_manifest_stays_out_of_git_so_each_install_takes_the_newest_commit():
    ignored = (APP / ".gitignore").read_text().splitlines()
    assert "julia/Manifest.toml" in ignored
