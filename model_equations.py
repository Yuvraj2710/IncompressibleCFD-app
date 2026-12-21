"""The equations behind a flow setup, for the app's model equations page.

Nothing here imports Streamlit, so the tests check it on its own. A visitor's choices
are an Options: the condition on each side of the rectangle, as IncompressibleCFD.jl
names the sides.
"""

from __future__ import annotations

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
