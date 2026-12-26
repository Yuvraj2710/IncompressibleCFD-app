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



def extrapolate(coarse: float, medium: float, fine: float) -> tuple[float, float | None]:
    """A quantity's value extrapolated at second order from three grids, each twice as fine
    as the one before, and the order they show; the order is None where the three do not
    converge monotonically, as a position on the grid's points may not."""
    if (coarse - medium) * (medium - fine) <= 0:
        return fine + (fine - medium) / 3, None
    order, limit = richardson(coarse, medium, fine)
    return limit, order

def rows(table: Table, **match) -> list[dict]:
    """The rows of a table as dictionaries, those whose columns hold the values given."""
    found = [dict(zip(table.header, row)) for row in table.rows]
    return [row for row in found if all(row[name] == value for name, value in match.items())]


def value(table: Table, column: str = "value", **match) -> float:
    """The one value of a column in the row the columns given pick out."""
    picked = rows(table, **match)
    if len(picked) != 1:
        raise KeyError(f"{len(picked)} rows match {match}")
    return picked[0][column]


def relative(found: float, reference: float) -> float:
    """The difference of a value from a reference, as a fraction of the reference."""
    return (found - reference) / abs(reference)


#: The heated cavity's quantities, as the tables name them.
HEATED_QUANTITIES = {
    "psi_mid": "ψ at the centre", "psi_max": "largest |ψ|", "psi_max_x": "  at x",
    "psi_max_y": "  at y", "u_max": "largest u on x = 0.5", "u_max_y": "  at y",
    "v_max": "largest v on y = 0.5", "v_max_x": "  at x", "Nu": "Nu, hot wall",
    "Nu_max": "largest local Nu", "Nu_max_y": "  at y"}
#: The heated cavity's references, the most accurate first: Le Quéré's spectral solution,
#: Hortmann et al.'s extrapolated multigrid one, then de Vahl Davis's coarser grids.
HEATED_CAVITY_SOURCES = ("Le Quéré (1991)", "Hortmann et al. (1990)", "de Vahl Davis (1983)")


def best_reference(references: Table, ra: float, quantity: str,
                   sources: tuple[str, ...] = HEATED_CAVITY_SOURCES) -> tuple[str, float] | None:
    """The most accurate reference value of a quantity at Ra, and its source; None if no
    source gives one."""
    for name in sources:
        picked = rows(references, Ra=ra, source=name, quantity=quantity)
        if picked:
            return name, picked[0]["value"]
    return None

#: The critical Rayleigh number of a layer between rigid plates, from linear theory
#: (Chandrasekhar 1961, §15).
RA_C = 1707.762
#: The period of the tall cavity's oscillation in Xin & Le Quéré's solution (Christon,
#: Gresho & Sutton 2002, Table III).
TALL_CAVITY_PERIOD = 3.4115


# ── non-Newtonian fluids ─────────────────────────────────────────────────────

def largest_difference(values: list[float], reference: list[float]) -> float:
    """The L∞ distance between two profiles at the same points: their largest difference."""
    return max(abs(a - b) for a, b in zip(values, reference, strict=True))


def at_heights(reference: Table, ys: list[float]) -> dict[str, list]:
    """The columns of a reference table at the heights ys, the walls' rows dropped."""
    picked = {row["y"]: row for row in rows(reference) if 0 < row["y"] < 1}
    return {name: [picked[y][name] for y in ys] for name in reference.header}


def their_errors(reference: Table, ys: list[float]) -> dict[int, float]:
    """The largest error of Syrakos et al.'s (2014) own solutions on 256, 512 and 1024 cells,
    from the errors in percent of u that their Table 2 gives against their 2048 × 2048 one."""
    found = at_heights(reference, ys)
    return {N: max(abs(e * u) / 100 for e, u in zip(found[f"err{N}"], found["u"]))
            for N in (256, 512, 1024)}


def offset(x: float, y: float, reference_x: float, reference_y: float) -> float:
    """How far a vortex's centre lies from a reference's, in L∞: the larger of the two."""
    return max(abs(x - reference_x), abs(y - reference_y))


#: Syrakos et al.'s (2014) averages of |u| and |v| over their 2048 × 2048 cells (Table 1).
SYRAKOS_NORMS = {"u": 5.555e-2, "v": 3.260e-2}


def shown_value(value: float | None, quantity: str = "") -> str:
    """A value as the convection tables show it: to six significant digits, a position to
    four decimals, or a dash for none."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if quantity.endswith(("_x", "_y")):
        return f"{value:.4f}"
    return f"{value:.6g}"


def signed(value: float, decimals: int) -> str:
    """A difference with its sign, and none where it rounds to zero."""
    rounded = round(value, decimals)
    return f"{0:.{decimals}f}" if rounded == 0 else f"{rounded:+.{decimals}f}"


def percent(fraction: float | None) -> str:
    """A relative difference in percent, with its sign, or a dash for none."""
    return "–" if fraction is None else signed(100 * fraction, 2) + "%"


def power(ra: float) -> str:
    """10³ and the like."""
    return "10" + str(round(math.log10(ra))).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))


#: The backward-facing step's eddies' points, which the tables and the chart name.
STEP_POINTS = {"x1": "x₁, lower reattachment", "x2": "x₂, upper separation",
               "x3": "x₃, upper reattachment"}
#: The columns of the eddies' centres.
STEP_CENTRES = {"psi_lower": "ψ lower", "x_lower": "x lower", "y_lower": "y lower",
                "omega_lower": "ω lower", "psi_upper": "ψ upper", "x_upper": "x upper",
                "y_upper": "y upper", "omega_upper": "ω upper"}

# ── verification ─────────────────────────────────────────────────────────────

#: Errors below this are rounding's, and their ratios no order.
ROUNDING = 1e-11
#: The formal order in space of each discretization of the studies of mms_space.csv: none
#: for van Leer's limiter, which has no single one.
SPACE_ORDERS = {"MAC2 central": "2", "MAC2 van Leer": "–", "MAC4": "4", "DGSEM p=2": "3",
                "DGSEM p=3": "4", "DGSEM p=4": "5"}


def series(table: Table, size: str, error: str, **match) -> tuple[list, list]:
    """The sizes (cells or elements across, or steps) and the errors of one convergence study, in
    the order run."""
    picked = rows(table, **match)
    return [row[size] for row in picked], [row[error] for row in picked]


def shown_error(value: float) -> str:
    """An error as the verification tables show it: a dash where it is missing."""
    return "–" if value != value else "0" if value == 0 else f"{value:.2e}"


def shown_orders(orders: list) -> str:
    """Orders between successive sizes, a dash where an error is at rounding level."""
    return "–" if all(order is None for order in orders) else ", ".join(
        "–" if order is None else f"{order:.2f}" for order in orders)


def observed(sizes: list, errors: list[float]) -> list[float | None]:
    """The observed order between each pair of successive sizes, none where either error is
    at rounding level, as an exact solution's is, or missing."""
    found = orders(sizes, [max(e, ROUNDING) for e in errors])
    return [None if k and (errors[k - 1] < ROUNDING or errors[k] < ROUNDING
                           or errors[k] != errors[k]) else order
            for k, order in enumerate(found)][1:]


# ── turbulent flows ──────────────────────────────────────────────────────────

#: The models that resolve the channel's viscous sublayer, as its tables name them, and as
#: the page does.
CHANNEL_MODELS = {"Chien": "Chien", "Launder-Sharma": "Launder–Sharma", "k-omega": "k-ω",
                  "SST": "SST", "Spalart-Allmaras": "Spalart–Allmaras"}
#: The DNS profiles of the channel, by their Re_τ: Lee & Moser's (2015) at high Re_τ, against
#: the wall functions, and Moser, Kim & Mansour's (1999) and Lee & Moser's at low Re_τ.
CHANNEL_DNS = {1000.512: "lee_moser_retau1000.csv", 1994.756: "lee_moser_retau2000.csv",
               5185.897: "lee_moser_retau5200.csv", 178.12: "moser_kim_mansour_retau180.csv",
               392.24: "moser_kim_mansour_retau395.csv", 543.496: "lee_moser_retau550.csv",
               587.19: "moser_kim_mansour_retau590.csv"}


def laplace_error(row: dict) -> float:
    """How far a static drop's pressure jump is from Laplace's sigma/R, relative to it."""
    return abs(relative(row["jump"], row["laplace"]))


def nominal(re_tau: float) -> int:
    """The Re_τ a DNS is known by, as its file names it: 1000 for Lee & Moser's 1000.512."""
    return int(CHANNEL_DNS[re_tau].split("retau")[1].removesuffix(".csv"))


def log_law(y_plus: float, kappa: float = 0.41, e: float = 9.8) -> float:
    """The log law the wall functions take, u⁺ = ln(E y⁺)/κ."""
    return math.log(e * y_plus) / kappa


def channel_deviation(y_plus: list[float], u: list[float], reference_y_plus: list[float],
                      reference_u: list[float]) -> float:
    """The largest relative deviation of a profile of U⁺ resolved to the wall from the DNS's
    at its points, the profile linear in y⁺ between its cells' centres, and between the wall,
    where it vanishes, and the first: as the package's example scores it."""
    ys, us = [0.0, *y_plus], [0.0, *u]
    return max(abs(interpolate(ys, us, y) / found - 1)
               for y, found in zip(reference_y_plus, reference_u))


#: The turbulence models of manufactured_turbulence's study, as its table names them, and their
#: fields.
TURBULENCE_MODELS = {"k-epsilon": "k-ε", "Launder-Sharma": "Launder–Sharma", "Chien": "Chien",
                     "k-omega": "k-ω", "SST": "SST", "Spalart-Allmaras": "Spalart–Allmaras"}
TURBULENCE_FIELDS = {"velocity": "velocity", "pressure": "pressure", "k": "k", "epsilon": "ε",
                     "omega": "ω", "nu_tilde": "ν̃", "c": "c"}
