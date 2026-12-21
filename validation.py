"""The precomputed results of the validation gallery, read from data/ without Streamlit.

The scripts in julia/results/ write them (README: Precomputed results): CSV files with
comment lines, each starting with #, then a header and the rows.
"""

from __future__ import annotations

import csv
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class Table:
    """A result: what it says of itself, its columns and its rows."""
    comments: tuple[str, ...]
    header: tuple[str, ...]
    rows: tuple[tuple, ...]

    def column(self, name: str) -> list:
        index = self.header.index(name)
        return [row[index] for row in self.rows]


def _cell(text: str):
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text


def read(name: str, folder: Path = DATA) -> Table:
    """The table of data/name."""
    lines = (folder / name).read_text().splitlines()
    comments = tuple(line[1:].strip() for line in lines if line.startswith("#"))
    body = [line for line in lines if line and not line.startswith("#")]
    found = list(csv.reader(body))
    return Table(comments, tuple(found[0]), tuple(tuple(_cell(cell) for cell in row)
                                                   for row in found[1:]))


def source(table: Table) -> str:
    """The source of a reference table: its first comment, up to its colon."""
    return table.comments[0].split(":")[0]


def orders(sizes: list[float], errors: list[float]) -> list[float | None]:
    """The observed order of each error against the one before, on cells of width 1/N:
    log(e_{k-1}/e_k) / log(N_k/N_{k-1}). The first has none."""
    return [None] + [math.log(errors[k - 1] / errors[k]) / math.log(sizes[k] / sizes[k - 1])
                     for k in range(1, len(errors))]


@dataclass(frozen=True)
class Profiles:
    """A solution's centreline profiles, u along x = 0.5 and v along y = 0.5, and the
    reference's at its points."""
    y: list[float]
    u: list[float]
    x: list[float]
    v: list[float]
    reference_y: list[float]
    reference_u: list[float]
    reference_x: list[float]
    reference_v: list[float]
    source: str


def cavity_profiles(re: int) -> Profiles:
    """The cavity's centrelines at Re = 100 against Ghia et al. (1982), or at Re = 1000
    against Botella & Peyret (1998)."""
    reference = {100: "ghia_re100", 1000: "botella_re1000"}[re]
    u, v = read(f"cavity_re{re}_u.csv"), read(f"cavity_re{re}_v.csv")
    ru, rv = read(f"{reference}_u.csv"), read(f"{reference}_v.csv")
    return Profiles(u.column("y"), u.column("u"), v.column("x"), v.column("v"),
                    ru.column("y"), ru.column("u"), rv.column("x"), rv.column("v"), source(ru))


def interpolate(xs: list[float], ys: list[float], x: float) -> float:
    """Linear interpolation of samples ys at ascending xs."""
    k = max(1, min(len(xs) - 1, next((i for i, xi in enumerate(xs) if xi > x), len(xs))))
    t = (x - xs[k - 1]) / (xs[k] - xs[k - 1])
    return (1 - t) * ys[k - 1] + t * ys[k]


def deviations(profiles: Profiles) -> tuple[list[float], list[float]]:
    """The solution's profiles less the reference's, at the reference's points, the
    profiles interpolated linearly: as the scripts score MAC2."""
    du = [interpolate(profiles.y, profiles.u, y) - u
          for y, u in zip(profiles.reference_y, profiles.reference_u)]
    dv = [interpolate(profiles.x, profiles.v, x) - v
          for x, v in zip(profiles.reference_x, profiles.reference_v)]
    return du, dv


def provenance(name: str, folder: Path = DATA) -> tuple[str, str]:
    """The script that wrote data/name, as julia/results/ holds it, and the package's
    version it ran, from data/manifest.toml."""
    entry = tomllib.loads((folder / "manifest.toml").read_text())[name]
    return f"julia/results/{entry['script']}", entry["package_version"]


@dataclass(frozen=True)
class StepProfiles:
    """The step's profiles across the channel at x: u and v, each at its own points, and
    the reference's at its points."""
    x: int
    y_u: list[float]
    u: list[float]
    y_v: list[float]
    v: list[float]
    reference_y: list[float]
    reference_u: list[float]
    reference_v: list[float]
    source: str


def step_profiles(x: int) -> StepProfiles:
    """The step's profiles at x = 3, 7 or 15 against Erturk (2008)."""
    u, v = read(f"step_re800_x{x}_u.csv"), read(f"step_re800_x{x}_v.csv")
    reference = read(f"erturk_re800_x{x}.csv")
    return StepProfiles(x, u.column("y"), u.column("u"), v.column("y"), v.column("v"),
                        reference.column("y"), reference.column("u"), reference.column("v"),
                        source(reference))


def richardson(coarse: float, medium: float, fine: float, ratio: float = 2) -> tuple[float, float]:
    """From a quantity on three grids, each `ratio` times finer than the one before: the
    order at which it converges, log((coarse − medium)/(medium − fine))/log(ratio), and its
    value extrapolated at second order, fine + (fine − medium)/(ratio² − 1)."""
    order = math.log(abs((coarse - medium) / (medium - fine))) / math.log(ratio)
    return order, fine + (fine - medium) / (ratio ** 2 - 1)
