"""The precomputed results in data/, checked without Julia.

The scripts in julia/results/ write them, the fast ones in julia/results/fast/ and the slow
ones in julia/results/slow/, and data/manifest.toml says which script wrote each, the
SHA-256 of julia/results/common.jl and the script then, and the package's version: the
fast ones' the package's as installed, the slow ones' it or an earlier one. CI's
Julia job runs julia/results/check.jl, which runs the fast scripts again; these tests
check what can be checked without running them.
"""

import csv
import hashlib
import re
import tomllib
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent
DATA = APP / "data"
RESULTS = APP / "julia" / "results"
MANIFEST = tomllib.loads((DATA / "manifest.toml").read_text())
#: The columns that hold names rather than numbers.
TEXT = {"solution", "method", "source", "quantity", "series", "flow", "scheme", "model", "case", "field",
        "scalar"}


def scripts(speed):
    return sorted(f"{speed}/{path.name}" for path in (RESULTS / speed).glob("*.jl"))


def rows(path):
    """The header and the rows of a result, its comment lines dropped."""
    lines = [line for line in path.read_text().splitlines() if line and not line.startswith("#")]
    found = list(csv.reader(lines))
    return found[0], found[1:]


def test_there_are_fast_and_slow_scripts():
    assert scripts("fast") and scripts("slow")


def test_each_result_is_listed_and_each_listed_result_is_there():
    files = sorted(path.name for path in DATA.iterdir() if path.name not in ("manifest.toml", "api.json"))
    assert files == sorted(MANIFEST)
    assert all(name.endswith(".csv") for name in files)


@pytest.mark.parametrize("name", sorted(MANIFEST))
def test_each_result_was_written_by_its_script_as_it_stands(name):
    entry = MANIFEST[name]
    script = RESULTS / entry["script"]
    assert script.is_file()
    sources = (RESULTS / "common.jl").read_bytes() + script.read_bytes()
    assert entry["sources_sha256"] == hashlib.sha256(sources).hexdigest()


def version(text):
    """A package version, such as 0.9.0, as a tuple of numbers to compare."""
    assert re.fullmatch(r"\d+\.\d+\.\d+", text)
    return tuple(int(part) for part in text.split("."))


def test_each_script_has_results_the_fast_by_one_version_and_the_slow_by_it_or_earlier():
    # A slow result, hours long, keeps the version it ran while its script does not change;
    # check.jl holds the fast ones to the package's version as installed
    assert {entry["script"] for entry in MANIFEST.values()} == set(scripts("fast") + scripts("slow"))
    fast = {entry["package_version"] for entry in MANIFEST.values()
            if entry["script"].startswith("fast/")}
    assert len(fast) == 1
    latest = version(fast.pop())
    assert all(version(entry["package_version"]) <= latest for entry in MANIFEST.values())


@pytest.mark.parametrize("name", sorted(MANIFEST))
def test_each_result_is_a_table_of_numbers_with_a_header_and_comments(name):
    path = DATA / name
    assert path.read_text().startswith("# ")
    header, found = rows(path)
    assert found and all(len(row) == len(header) for row in found)
    assert all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", column) for column in header)
    for column, cells in zip(header, zip(*found)):
        if column in TEXT:
            assert all(cell and cell == cell.strip() for cell in cells)
        else:
            for cell in cells:
                float(cell)      # a number, or NaN where a reference gives none


@pytest.mark.parametrize("name, source", [
    ("ghia_re100_u.csv", "Ghia, Ghia & Shin (1982)"), ("ghia_re100_v.csv", "Ghia, Ghia & Shin (1982)"),
    ("botella_re1000_u.csv", "Botella & Peyret (1998)"),
    ("botella_re1000_v.csv", "Botella & Peyret (1998)"),
])
def test_a_reference_table_keeps_its_source(name, source):
    path = DATA / name
    assert path.read_text().splitlines()[0].startswith(f"# {source}")
    assert len(rows(path)[1]) == 17


def test_ci_checks_the_results_and_that_the_check_can_fail():
    workflow = (APP / ".github" / "workflows" / "ci.yml").read_text()
    assert "julia --project=julia julia/results/check.jl\n" in workflow
    assert "! julia --project=julia julia/results/check.jl altered" in workflow
    # The step's sed alters a value of the committed result, so the check has something to catch
    (pattern, replacement), = re.findall(r"sed -i 's/(.+?)/(.+?)/' altered/", workflow)
    text = (DATA / "cavity_re100_deviations.csv").read_text()
    pattern = pattern.replace("\\.", ".").replace(".", r"\.")
    assert re.subn(pattern, replacement, text, flags=re.MULTILINE)[1] == 1
