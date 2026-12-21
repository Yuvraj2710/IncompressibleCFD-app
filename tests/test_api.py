"""The dump of the package's API in data/api.json, checked without Julia.

julia/dump_api.jl writes it from the package as installed, and CI's Julia job checks that it
is current; these tests check its form, and that it holds every name, keyword and field the
model equations page refers to (julia/references.txt).
"""

import json
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent
API = json.loads((APP / "data" / "api.json").read_text())
ENTRIES = {entry["name"]: entry for entry in API["names"]}
KINDS = {"function", "type", "abstract type", "macro", "module", "constant"}


def test_the_dump_names_the_package_and_its_version():
    assert API["package"] == "IncompressibleCFD"
    assert all(part.isdigit() for part in API["version"].split("."))


def test_the_names_are_sorted_and_each_once():
    names = [entry["name"] for entry in API["names"]]
    assert names and names == sorted(names) and len(set(names)) == len(names)


@pytest.mark.parametrize("name", sorted(ENTRIES))
def test_each_entry_has_its_kind_documentation_and_methods(name):
    entry = ENTRIES[name]
    assert set(entry) == {"name", "kind", "doc", "supertype", "fields", "methods"}
    assert entry["kind"] in KINDS
    assert isinstance(entry["doc"], str) and entry["doc"] == entry["doc"].strip()
    for method in entry["methods"]:
        assert set(method) == {"signature", "keywords", "doc"}
        assert method["signature"].startswith(f"{name}(") and method["signature"].endswith(")")
        assert method["keywords"] == sorted(method["keywords"])
    signatures = [method["signature"] for method in entry["methods"]]
    assert signatures == sorted(signatures)
    if entry["kind"] == "function":
        assert entry["methods"] and not entry["fields"]
    if entry["kind"] == "abstract type":
        assert not entry["fields"]
    for field in entry["fields"]:
        assert set(field) == {"name", "type", "note"} and field["name"] and field["type"]


def test_the_documentation_is_the_source_comments_joined_into_paragraphs():
    assert ENTRIES["simulate"]["doc"].startswith("Run a problem with a discretization and a time scheme")
    assert "\n" not in ENTRIES["cell_faces"]["doc"]
    # A one-line definition's own comment, and the field's note at the end of its line
    assert ENTRIES["RK3"]["doc"] == "low-storage RK3, convection and diffusion explicit"
    nx, = [field for field in ENTRIES["MAC2"]["fields"] if field["name"] == "Nx"]
    assert nx == {"name": "Nx", "type": "Int64", "note": "cells along x"}


def references():
    lines = (APP / "julia" / "references.txt").read_text().splitlines()
    return [line for line in lines if line.strip()]


@pytest.mark.parametrize("reference", references())
def test_each_reference_of_the_model_equations_has_its_entry(reference):
    if ":" in reference:                                # a keyword of a constructor or function
        name, keyword = reference.split(":")
        assert any(keyword in method["keywords"] for method in ENTRIES[name]["methods"])
    else:
        name, field = reference.split(".")
        if name == "IncompressibleCFD":                 # a function the package does not export
            return
        assert field in [f["name"] for f in ENTRIES[name]["fields"]]
