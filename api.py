"""The package's API, read from data/api.json without Streamlit.

julia/dump_api.jl writes the file (README: The Julia project): each exported name with its
kind, its documentation, its methods' signatures and keywords, and a type's fields.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from urllib.parse import quote

API = Path(__file__).resolve().parent / "data" / "api.json"
#: The API reference's address, relative to any page of the app.
PAGE = "api-reference"
#: The kinds, in the order the page offers them.
KINDS = ("type", "abstract type", "function", "macro", "constant", "module")


@cache
def load(path: Path = API) -> dict:
    """The dump: the package, its version and its names."""
    return json.loads(path.read_text())


def entries(path: Path = API) -> dict[str, dict]:
    """Each exported name's entry, by name."""
    return {entry["name"]: entry for entry in load(path)["names"]}


def search(text: str = "", kinds: tuple[str, ...] = (), path: Path = API) -> list[dict]:
    """The entries whose name, documentation, signatures or fields hold each word of text
    (case aside), of the kinds given (all, if none): those whose name holds the text first."""
    words = text.lower().split()
    found = []
    for entry in load(path)["names"]:
        if kinds and entry["kind"] not in kinds:
            continue
        haystack = " ".join([entry["name"], entry["doc"], entry["supertype"],
                             *(method["signature"] + " " + method["doc"] for method in entry["methods"]),
                             *(field["name"] + " " + field["note"] for field in entry["fields"])]).lower()
        if all(word in haystack for word in words):
            found.append(entry)
    return sorted(found, key=lambda entry: not all(w in entry["name"].lower() for w in words))


def name_of(reference: str) -> str | None:
    """The exported name a Julia reference of the model equations names ("Name:keyword" or
    "Name.field"), or None for a method the package does not export."""
    name = re.split(r"[:.]", reference)[0]
    return None if name == "IncompressibleCFD" else name


def link(reference: str, path: Path = API) -> str | None:
    """The address of the API reference at the entry a Julia reference names, or None if it
    names no exported name."""
    name = name_of(reference)
    return f"{PAGE}?name={quote(name)}" if name in entries(path) else None


_MARKDOWN = re.compile(r"([\\*_$<>#\[\]|~])")


def plain(text: str) -> str:
    """Text for Markdown as written: what Markdown would read as emphasis, mathematics, HTML or
    a link escaped, but code between backticks kept as code."""
    parts = re.split(r"(`[^`]*`)", text)
    return "".join(part if part.startswith("`") else _MARKDOWN.sub(r"\\\1", part) for part in parts)
