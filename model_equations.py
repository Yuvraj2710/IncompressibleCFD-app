"""The equations behind a flow setup, for the app's model equations page.

Nothing here imports Streamlit, so the tests check it on its own. A visitor's choices
are an Options: the condition on each side of the rectangle, as IncompressibleCFD.jl
names the sides. sections() turns them into the equations, each with the symbols it
uses, and each symbol names the Julia keyword, field or method that sets it.
latex_document() turns them into the LaTeX download.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields, replace
from typing import Iterator, Optional

#: The sides of the rectangle [0, Lx] x [0, Ly], in the package's order.
SIDES = ("south", "east", "north", "west")
#: The side across from each, with which a periodic side pairs.
OPPOSITE = {"south": "north", "north": "south", "east": "west", "west": "east"}
CONDITIONS = {
    "no_slip": "No-slip wall at rest",
    "moving": "Moving wall",
    "free_slip": "Free-slip wall",
    "periodic": "Periodic",
    "inflow": "Inflow",
    "outflow": "Outflow",
}
BOOLEAN = {False: "No", True: "Yes"}


@dataclass(frozen=True)
class Options:
    """A flow setup as the visitor picks it. Choices that do not apply are ignored.

    A moving north wall is the cavity's lid, which slides at the lid speed; a moving
    wall on another side slides at a speed of its own."""

    south: str = "no_slip"
    east: str = "no_slip"
    north: str = "moving"
    west: str = "no_slip"
    ramp: bool = False

    @property
    def lid(self) -> bool:
        return self.north == "moving"

    def condition(self, side: str) -> str:
        return getattr(self, side)

    @property
    def cavity_walls(self) -> bool:
        """Whether the sides are the cavity's walls, the only ones LidDrivenCavity has."""
        return (self.south, self.east, self.north, self.west) == (
            "no_slip", "no_slip", "moving", "no_slip")


OPTION_NAMES = tuple(f.name for f in fields(Options))

#: Setups to start from, each a flow the package solves, by what the sidebar shows.
EXAMPLES = {
    "Lid-driven cavity": Options(),
    "Lid-driven cavity, lid ramped up from rest": Options(ramp=True),
    "Channel from an inflow to an outflow": Options(east="outflow", north="no_slip",
                                                    west="inflow"),
    "Couette flow, periodic along x": Options(east="periodic", west="periodic"),
    "Layer over a moving wall, periodic along x": Options(south="moving", east="periodic",
                                                          north="free_slip", west="periodic"),
}


def _without(choices: dict, *keys) -> dict:
    return {key: value for key, value in choices.items() if key not in keys}


def choices(name: str, options: Options) -> Optional[dict]:
    """The choices for one option, given the options before it, or None where it does not apply.

    A periodic side pairs with the side across from it: north is periodic exactly when
    south is, and west exactly when east is.
    """
    if name in ("south", "east"):
        return CONDITIONS
    if name in ("north", "west"):
        if options.condition(OPPOSITE[name]) == "periodic":
            return {"periodic": CONDITIONS["periodic"]}
        return _without(CONDITIONS, "periodic")
    if name == "ramp":
        return BOOLEAN if options.lid else None
    raise ValueError(f"No option is called {name!r}")


def normalise(options: Options) -> Options:
    """options with each choice that does not apply at its default, and the others allowed.

    A choice the options before it rule out falls back to the first one they allow.
    """
    defaults = Options()
    values: dict = {}
    for name in OPTION_NAMES:
        allowed = choices(name, replace(defaults, **values))
        value = getattr(options, name)
        if allowed is None:
            value = getattr(defaults, name)
        elif value not in allowed:
            value = next(iter(allowed))
        values[name] = value
    return Options(**values)


# ── the setup in an address ──────────────────────────────────────────────────

_TRUE, _FALSE = "yes", "no"


def to_query(options: Options) -> dict[str, str]:
    """The query parameters of an address that opens at options: the choices that
    differ from the defaults, so that the default setup has an address without any."""
    options, defaults = normalise(options), Options()
    query = {}
    for name in OPTION_NAMES:
        value = getattr(options, name)
        if value != getattr(defaults, name):
            query[name] = (_TRUE if value else _FALSE) if isinstance(value, bool) else value
    return query


def from_query(query: dict[str, str]) -> dict:
    """The choices query parameters name, leaving out what names no choice: a link
    from an older version of the page, or a mistyped one, opens what it can."""
    found = {}
    for name in OPTION_NAMES:
        value = query.get(name)
        if value is None:
            continue
        if isinstance(getattr(Options(), name), bool):
            if value in (_TRUE, _FALSE):
                found[name] = value == _TRUE
        elif value in CONDITIONS:
            found[name] = value
    return found


def all_options() -> Iterator[Options]:
    """Every distinct setup the choices allow."""
    defaults = Options()

    def extend(values: dict, index: int) -> Iterator[Options]:
        if index == len(OPTION_NAMES):
            yield Options(**values)
            return
        name = OPTION_NAMES[index]
        allowed = choices(name, replace(defaults, **values))
        for value in (allowed if allowed is not None else [getattr(defaults, name)]):
            yield from extend({**values, name: value}, index + 1)

    yield from extend({}, 0)


# ── equations ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Symbol:
    """A symbol of the equations and where its value comes from.

    julia is "Name:keyword" for a keyword of a constructor or function, "Name.field" for
    a field of a type, given as its positional argument, or "IncompressibleCFD.method"
    for a method of the package that a problem of one's own may extend. The equations
    are nondimensional, so a symbol has no unit.
    """

    tex: str
    meaning: str
    julia: str = ""


@dataclass(frozen=True)
class Section:
    """A group of equations, with the text around them and the symbols they use."""

    title: str
    text: str
    equations: tuple[str, ...]
    symbols: tuple[Symbol, ...] = ()
    after: str = ""


SYMBOL_U_LID = Symbol(r"U_{\mathrm{lid}}", "speed of the lid; it sets $\\nu$ even where no wall "
                      "moves", "LidDrivenCavity:ulid")
SYMBOL_T = Symbol("t", "time, up to `tend` for a run that does not go to a steady state",
                  "simulate:tend")
SYMBOL_LID_SPEED = Symbol("U(t)", "speed of the lid at time $t$", "IncompressibleCFD.lid_speed")

#: For each side: the coordinate across it, where it lies, and its letter.
_SIDE = {
    "south": ("y", "0", "S"),
    "east": ("x", "L_x", "E"),
    "north": ("y", "L_y", "N"),
    "west": ("x", "0", "W"),
}


def _along(side: str) -> str:
    """The coordinate along a side."""
    return "x" if _SIDE[side][0] == "y" else "y"


def _components(side: str, normal: str, tangential: str) -> str:
    """The conditions on u and v at a side, u first, from those on the normal and the
    tangential component."""
    u, v = (tangential, normal) if _SIDE[side][0] == "y" else (normal, tangential)
    return f"{u}, \\quad {v}"


def _side_equation(o: Options, side: str) -> tuple[str, tuple[Symbol, ...]]:
    """The condition on one side, with the symbols it brings."""
    across, at, letter = _SIDE[side]
    along = _along(side)
    normal = "v" if across == "y" else "u"
    tangential = "u" if across == "y" else "v"
    where = rf" \qquad \mathrm{{at}}\ {across} = {at}"
    condition = o.condition(side)
    if condition == "no_slip":
        return f"u = 0, \\quad v = 0{where}", ()
    if condition == "moving" and side == "north":
        return _components(side, "v = 0", "u = U(t)") + where, (SYMBOL_LID_SPEED,)
    if condition == "moving":
        speed = rf"U_{{\mathrm{{{letter}}}}}"
        return (_components(side, f"{normal} = 0", f"{tangential} = {speed}({along}, t)") + where,
                (Symbol(speed, f"speed of the {side} wall along ${along}$, positive toward "
                        f"increasing ${along}$", "NoSlip.wall_velocity"),))
    if condition == "free_slip":
        shear = rf"\frac{{\partial {tangential}}}{{\partial {across}}} = 0"
        return _components(side, f"{normal} = 0", shear) + where, ()
    if condition == "inflow":
        velocity = rf"\mathbf{{g}}_{{\mathrm{{{letter}}}}}"
        return (rf"(u, v) = {velocity}({along}, t){where}",
                (Symbol(velocity, f"velocity $(u, v)$ that the {side} side prescribes",
                        "Inflow.velocity"),))
    if condition == "outflow":
        return (rf"\frac{{\partial u}}{{\partial {across}}} = 0, \quad "
                rf"\frac{{\partial v}}{{\partial {across}}} = 0, \quad p = 0{where}", ())
    # Periodic, with the side across: the two give one equation, at the first of them.
    ends = ("(x, 0, t)", "(x, L_y, t)") if across == "y" else ("(0, y, t)", "(L_x, y, t)")
    return (rf"\mathbf{{u}}{ends[0]} = \mathbf{{u}}{ends[1]}, \quad p{ends[0]} = p{ends[1]}", ())


def _mass_and_momentum(o: Options) -> Section:
    return Section(
        "Mass and momentum",
        "An incompressible fluid fills the rectangle $(0, L_x) \\times (0, L_y)$. Its mass and "
        "momentum balance as the Navier–Stokes equations, with the convective term in "
        "divergence form, as the package discretizes it. `simulate` solves them, to a steady "
        "state or up to a time `tend`.",
        (r"\nabla \cdot \mathbf{u} = 0",
         r"\frac{\partial \mathbf{u}}{\partial t} + \nabla \cdot (\mathbf{u} \otimes \mathbf{u})"
         r" = -\nabla p + \nu \nabla^2 \mathbf{u}",
         r"\nu = \frac{|U_{\mathrm{lid}}|}{\mathrm{Re}}"),
        (Symbol(r"\mathbf{u} = (u, v)", "velocity"),
         Symbol("p", "pressure divided by the density"),
         SYMBOL_T,
         Symbol(r"\nu", "kinematic viscosity", "IncompressibleCFD.viscosity"),
         Symbol(r"\mathrm{Re}", "Reynolds number, $\\lvert U_{\\mathrm{lid}} \\rvert\\,L / \\nu$",
                "LidDrivenCavity:Re"),
         SYMBOL_U_LID,
         Symbol("L_x", "width of the rectangle", "LidDrivenCavity:Lx"),
         Symbol("L_y", "height of the rectangle", "LidDrivenCavity:Ly")),
        "The equations are nondimensional: lengths are in units of the $L$ in $\\mathrm{Re}$, "
        "so with $L_x = 1$ the Reynolds number is based on the width of the cavity.",
    )


def _initial_condition(o: Options) -> Section:
    text = "The flow starts at rest: `LidDrivenCavity` has no initial velocity of its own."
    if o.lid:
        text += (" The lid speeds up from rest, [eq:Lid speed]." if o.ramp else
                 " The lid starts at full speed at once.")
    return Section("Initial condition", text, (r"\mathbf{u}(x, y, 0) = \mathbf{0}",))


def _boundary_conditions(o: Options) -> Section:
    equations, symbols = [], []
    for side in SIDES:
        if o.condition(side) == "periodic" and side in ("north", "west"):
            continue
        equation, brought = _side_equation(o, side)
        equations.append(equation)
        symbols += brought
    text = "Each side takes a condition of its own. "
    if o.cavity_walls:
        text += "These are the cavity's walls, which `LidDrivenCavity` has."
    else:
        text += ("`LidDrivenCavity` has the cavity's walls only: a problem of one's own sets "
                 "these sides by extending `IncompressibleCFD.boundary_conditions`, as the "
                 "package's README shows.")
    if o.lid:
        text += " The lid slides along the north side at $U(t)$, [eq:Lid speed]."
    conditions = {o.condition(side) for side in SIDES}
    walls = [side for side in SIDES if o.condition(side) == "moving" and side != "north"]
    varying = ([("the speed of a moving wall", "`NoSlip((s, t) -> u)`")] * bool(walls)
               + [("the velocity of an inflow", "`Inflow((s, t) -> (u, v))`")]
               * ("inflow" in conditions))
    if varying:
        what = _and([name for name, _ in varying])
        text += (f" {what[0].upper()}{what[1:]} may vary along the side and in time, as in "
                 f"{_and([code for _, code in varying])}, $s$ being the coordinate along the side.")
    if "outflow" in conditions:
        after = ("An outflow holds $p = 0$, which fixes the constant the pressure is otherwise "
                 "free to take.")
    else:
        after = ("No side fixes the pressure, so it is determined only up to a constant, which "
                 "the solver leaves out of its pressure equation.")
        if "inflow" in conditions:
            after += (" Continuity needs the inflows to carry no net flow into the rectangle, "
                      "$\\oint \\mathbf{u} \\cdot \\mathbf{n}\\,\\mathrm{d}s = 0$: the solver drops "
                      "whatever net inflow they have.")
    return Section("Boundary conditions", text, tuple(equations), tuple(symbols), after)


def _lid_speed(o: Options) -> Section:
    if not o.ramp:
        return Section("Lid speed", "The lid slides at a constant speed, `ulid`.",
                       (r"U(t) = U_{\mathrm{lid}}",), (SYMBOL_LID_SPEED, SYMBOL_U_LID))
    return Section(
        "Lid speed",
        "The lid speeds up smoothly from rest over the time $t_{\\mathrm{r}}$, `tramp`, then "
        "slides at `ulid`.",
        (r"U(t) = U_{\mathrm{lid}} \sin^2\left(\frac{\pi}{2} \min\left(\frac{t}{t_{\mathrm{r}}}, "
         r"1\right)\right)",),
        (SYMBOL_LID_SPEED, SYMBOL_U_LID,
         Symbol(r"t_{\mathrm{r}}", "time over which the lid speeds up", "LidDrivenCavity:tramp"),
         SYMBOL_T),
        "A run to a steady state does not stop before $t_{\\mathrm{r}}$.",
    )


def sections(options: Options) -> list[Section]:
    """The equations of a setup, from the balances to the conditions on the sides."""
    o = normalise(options)
    found = [_mass_and_momentum(o), _initial_condition(o), _boundary_conditions(o)]
    if o.lid:
        found.append(_lid_speed(o))
    return _referred(found)


#: A reference in a section's text to the first equation of another section, by title.
_REFERENCE = re.compile(r"\[eq:([^\]]+)\]")


def _first_numbers(found: list[Section]) -> dict[str, int]:
    """The number of the first equation of each section, by title."""
    first, number = {}, 1
    for section in found:
        first[section.title] = number
        number += len(section.equations)
    return first


def _referred(found: list[Section]) -> list[Section]:
    """The sections with each reference to another section's equation as its number."""
    first = _first_numbers(found)

    def number(match: re.Match) -> str:
        return f"equation ({first[match.group(1)]})"
    return [replace(section, text=_REFERENCE.sub(number, section.text),
                    after=_REFERENCE.sub(number, section.after)) for section in found]


def numbered(options: Options) -> list[tuple[Section, list[int]]]:
    """The sections of a setup, each with the numbers of its equations: they count from
    1 in the order of the page."""
    found = sections(options)
    first = _first_numbers(found)
    return [(section, list(range(first[section.title],
                                 first[section.title] + len(section.equations))))
            for section in found]


def tagged(equation: str, number: int) -> str:
    """An equation with its number, as KaTeX and LaTeX's amsmath show it."""
    return rf"{equation} \tag{{{number}}}"


def used_in(options: Options) -> dict[str, list[int]]:
    """The numbers of the equations each symbol is used in, by its TeX: those of the
    sections that declare it."""
    found: dict[str, list[int]] = {}
    for section, numbers in numbered(options):
        for symbol in section.symbols:
            found.setdefault(symbol.tex, [])
            found[symbol.tex] += [n for n in numbers if n not in found[symbol.tex]]
    return found


def numbers_text(numbers: list[int]) -> str:
    """Equation numbers as a list, with a run of three or more as a range: (1), (3)–(5)."""
    runs: list[list[int]] = []
    for number in sorted(numbers):
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    return ", ".join(f"({run[0]})–({run[-1]})" if len(run) > 2
                     else ", ".join(f"({n})" for n in run) for run in runs)


def symbols(options: Options) -> list[Symbol]:
    """The symbols of a setup's equations, each once, in the order they first appear."""
    seen: dict[str, Symbol] = {}
    for section in sections(options):
        for symbol in section.symbols:
            seen.setdefault(symbol.tex, symbol)
    return list(seen.values())


#: The module whose methods a problem of one's own extends.
PACKAGE = "IncompressibleCFD"


def julia_name(reference: str) -> str:
    """How a symbol's Julia reference reads: Name(keyword = …), Name(field) or the
    qualified name of a method."""
    if ":" in reference:
        name, keyword = reference.split(":")
        return f"{name}({keyword} = …)"
    name, field = reference.split(".")
    return reference if name == PACKAGE else f"{name}({field})"


def symbol_table(options: Options) -> str:
    """The symbols as a Markdown table."""
    o = normalise(options)
    rows = ["| Symbol | Meaning | Julia | Used in |", "|---|---|---|---|"]
    where = used_in(o)
    for symbol in symbols(o):
        julia = f"`{julia_name(symbol.julia)}`" if symbol.julia else ""
        rows.append(f"| ${symbol.tex}$ | {symbol.meaning} | {julia} | "
                    f"{numbers_text(where[symbol.tex])} |")
    return "\n".join(rows)


# ── in words ─────────────────────────────────────────────────────────────────

def _and(phrases: list[str]) -> str:
    return phrases[0] if len(phrases) == 1 else ", ".join(phrases[:-1]) + " and " + phrases[-1]


#: How the sides of each condition read, for one side and for several.
_PHRASES = {
    "no_slip": ("a wall at rest on the {} side", "walls at rest on the {} sides"),
    "moving": ("a wall moving along itself on the {} side",
               "walls moving along themselves on the {} sides"),
    "free_slip": ("a free-slip wall on the {} side", "free-slip walls on the {} sides"),
    "inflow": ("an inflow through the {} side", "inflows through the {} sides"),
    "outflow": ("an outflow through the {} side", "outflows through the {} sides"),
}


def summary(options: Options) -> str:
    """One sentence that names the setup."""
    o = normalise(options)
    groups: dict[str, list[str]] = {}
    for side in SIDES:
        condition = o.condition(side)
        if condition == "moving" and side == "north":
            condition = "lid"
        groups.setdefault(condition, []).append(side)
    phrases = []
    for condition, sides in groups.items():
        if condition == "lid":
            phrases.append("the lid sliding along the north side"
                           + (", sped up from rest" if o.ramp else ""))
        elif condition == "periodic":
            directions = ["$x$"] * ("east" in sides) + ["$y$"] * ("south" in sides)
            phrases.append("the sides periodic along " + _and(directions))
        else:
            one, several = _PHRASES[condition]
            phrases.append((one if len(sides) == 1 else several).format(_and(sides)))
    head = "A lid-driven cavity" if o.cavity_walls else "A flow in a rectangle"
    return f"{head}, with {_and(phrases)}."


def assumptions(options: Options) -> list[str]:
    """What the equations of a setup take for granted."""
    o = normalise(options)
    conditions = {o.condition(side) for side in SIDES}
    found = ["The fluid is incompressible and Newtonian, with a constant density and viscosity.",
             "The flow is two-dimensional, and no body force acts on it.",
             "The equations are nondimensional, and $p$ is the pressure divided by the density."]
    if "outflow" not in conditions:
        found.append("No side fixes the pressure, which is determined only up to a constant.")
        if "inflow" in conditions:
            found.append("The inflows carry no net flow into the rectangle.")
    if o.south == "periodic":
        found.append("The flow repeats along $y$ with the period $L_y$.")
    if o.east == "periodic":
        found.append("The flow repeats along $x$ with the period $L_x$.")
    if o.lid and not o.ramp:
        found.append("The lid starts at full speed at once.")
    return found


# ── the LaTeX download ───────────────────────────────────────────────────────

_TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
                "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                "$": r"\$"}


def _tex_escape(text: str) -> str:
    return "".join(_TEX_SPECIAL.get(char, char) for char in text)


def _tex_code(text: str) -> str:
    """Code in typewriter type, which may break after a bracket or a dot."""
    return r"\texttt{" + re.sub(r"([(.])", r"\1\\allowbreak{}", _tex_escape(text)) + "}"


def _tex_text(markdown: str) -> str:
    """Text with `code` and $math$ as LaTeX: code in typewriter type, math left as it is."""
    out = []
    for n, part in enumerate(markdown.split("`")):
        if n % 2:
            out.append(_tex_code(part))
            continue
        for m, piece in enumerate(part.split("$")):
            out.append("$" + piece + "$" if m % 2 else _tex_escape(piece))
    return "".join(out)


def latex_document(options: Options) -> str:
    """The equations of a setup as a LaTeX document of its own."""
    o = normalise(options)
    lines = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{array,longtable,booktabs}",
        r"\usepackage[margin=2.5cm]{geometry}",
        r"\usepackage{parskip}",
        r"\title{Model equations}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
        "",
        _tex_text(summary(o)),
        "",
        r"\section*{Assumptions}",
        r"\begin{itemize}",
    ]
    lines += [r"\item " + _tex_text(text) for text in assumptions(o)]
    lines += [r"\end{itemize}", ""]
    for section, numbers in numbered(o):
        lines += [r"\section*{" + _tex_escape(section.title) + "}", ""]
        if section.text:
            lines += [_tex_text(section.text), ""]
        for equation, number in zip(section.equations, numbers):
            lines += [r"\begin{equation}", equation, rf"\label{{eq:{number}}}", r"\end{equation}"]
        if section.after:
            lines += ["", _tex_text(section.after)]
        lines.append("")
    # The meanings and the Julia names wrap, so that the table fits between the margins
    lines += [r"\section*{Symbols}", r"\begingroup\small",
              r"\begin{longtable}{@{}l >{\raggedright\arraybackslash}p{5.6cm} "
              r">{\raggedright\arraybackslash}p{5.4cm} >{\raggedright\arraybackslash}p{1.8cm}@{}}",
              r"\toprule", r"Symbol & Meaning & Julia & Used in \\", r"\midrule",
              r"\endhead"]
    where = used_in(o)
    for symbol in symbols(o):
        julia = _tex_code(julia_name(symbol.julia)) if symbol.julia else ""
        used = numbers_text(where[symbol.tex]).replace("–", "--")
        lines.append(f"${symbol.tex}$ & {_tex_text(symbol.meaning)} & {julia} & {used} \\\\")
    lines += [r"\bottomrule", r"\end{longtable}", r"\endgroup", "", r"\end{document}"]
    return "\n".join(lines) + "\n"
