"""The equations behind a flow setup, for the app's model equations page.

Nothing here imports Streamlit, so the tests check it on its own. A visitor's choices
are an Options: the cavity with the condition on each side of the rectangle, as
IncompressibleCFD.jl names the sides, or one of the package's own problems. sections()
turns them into the equations, each with the symbols it uses, and each symbol names the
Julia keyword, field or method that sets it.
latex_document() and pdf_document() turn them into the downloads.
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import logging
import re
from dataclasses import dataclass, fields, replace
from typing import Callable, Iterator, Optional

#: The sides of the rectangle [0, Lx] x [0, Ly], in the package's order.
SIDES = ("south", "east", "north", "west")
#: The side across from each, with which a periodic side pairs.
OPPOSITE = {"south": "north", "north": "south", "east": "west", "west": "east"}
#: The flows the page sets out: the cavity, whose sides and scalars the visitor picks, or
#: one of the package's own problems, whose type sets its sides, its scalar and its fluid.
PROBLEMS = {
    "cavity": "Lid-driven cavity, with sides you set",
    "step": "Backward-facing step",
    "heated_cavity": "Differentially heated cavity",
    "rayleigh_benard": "Rayleigh–Bénard convection",
    "turbulent_channel": "Turbulent channel",
    "turbulent_step": "Turbulent backward-facing step",
    "static_drop": "Static drop",
    "capillary_wave": "Capillary wave",
    "rising_bubble": "Rising bubble",
    "rayleigh_taylor": "Rayleigh–Taylor instability",
    "dam_break": "Dam break",
}
#: The package's problems that buoyancy drives, whose type carries a temperature T.
BUOYANT_PROBLEMS = ("heated_cavity", "rayleigh_benard")
#: The package's turbulent problems, whose type carries a turbulence model.
TURBULENT_PROBLEMS = ("turbulent_channel", "turbulent_step")
#: The package's problems of two immiscible fluids, which a phase field φ, a volume fraction c
#: or a conservative level set ψ tells apart.
PHASE_PROBLEMS = ("static_drop", "capillary_wave", "rising_bubble", "rayleigh_taylor",
                  "dam_break")
#: How the fluids are told apart: by a phase field's diffuse interface, by a volume fraction's
#: sharp one, or by a conservative level set's profile, which a reinitialization keeps.
INTERFACES = {"phase_field": "Phase field", "vof": "Volume of fluid",
              "level_set": "Conservative level set"}
#: How each problem of two fluids may tell them apart, as its type takes it.
_PROBLEM_INTERFACES = {"static_drop": ("phase_field", "vof", "level_set"),
                       "capillary_wave": ("phase_field",),
                       "rising_bubble": ("phase_field", "vof", "level_set"),
                       "rayleigh_taylor": ("phase_field",), "dam_break": ("vof", "level_set")}
#: The sides of the backward-facing step, as BackwardFacingStep and TurbulentBackwardStep set
#: them.
_STEP_SIDES = {"south": "no_slip", "east": "outflow", "north": "no_slip", "west": "inflow"}
CONDITIONS = {
    "no_slip": "No-slip wall at rest",
    "moving": "Moving wall",
    "free_slip": "Free-slip wall",
    "periodic": "Periodic",
    "inflow": "Inflow",
    "outflow": "Outflow",
}
#: The conditions of a scalar on a side: periodic where the flow is, and only there.
SCALAR_CONDITIONS = {
    "dirichlet": "Dirichlet: its value",
    "neumann": "Neumann: its normal derivative",
    "periodic": "Periodic",
}
#: How the viscosity varies: not at all, prescribed, or with the strain rate; or the eddy
#: viscosity of a turbulence model joins it, from the fields of turbulence the flow carries.
VISCOSITIES = {
    "constant": "Constant",
    "prescribed": "Prescribed in space and time",
    "power_law": "Power law",
    "bingham": "Bingham plastic",
    "carreau": "Carreau fluid",
    "k_epsilon": "k-ε turbulence model with wall functions",
    "launder_sharma": "Launder–Sharma low-Reynolds-number k-ε model",
    "chien": "Chien's low-Reynolds-number k-ε model",
    "k_omega": "Wilcox's k-ω model",
    "sst": "Menter's k-ω SST model",
    "spalart_allmaras": "Spalart–Allmaras model",
}
#: The viscosities that are turbulence models, which close the Reynolds-averaged equations:
#: the k-ε model, with wall functions at the walls, and the others, which resolve the viscous
#: sublayer there instead.
TURBULENCE_MODELS = ("k_epsilon", "launder_sharma", "chien", "k_omega", "sst",
                     "spalart_allmaras")
#: The low-Reynolds-number k-ε models.
LOW_RE_MODELS = ("launder_sharma", "chien")
#: The k-ω models.
K_OMEGA_MODELS = ("k_omega", "sst")
#: The models that resolve the viscous sublayer at the walls.
RESOLVING_MODELS = LOW_RE_MODELS + K_OMEGA_MODELS + ("spalart_allmaras",)
#: The package's type of each turbulence model.
TURBULENCE_TYPES = {"k_epsilon": "KEpsilon", "launder_sharma": "LaunderSharmaKEpsilon",
                    "chien": "ChienKEpsilon", "k_omega": "KOmega", "sst": "KOmegaSST",
                    "spalart_allmaras": "SpalartAllmaras"}
#: The turbulence models each of the package's turbulent problems takes: of the page's,
#: TurbulentBackwardStep takes the k-ε model with wall functions alone.
_PROBLEM_MODELS = {"turbulent_channel": TURBULENCE_MODELS, "turbulent_step": ("k_epsilon",)}
#: How the density varies: not at all, prescribed, or with the scalar, which carries it.
DENSITIES = {
    "constant": "Constant",
    "prescribed": "Prescribed in space and time",
    "scalar": "A function of the scalar",
}
#: How the cells lie along each direction: uniform, clustered by a hyperbolic tangent toward
#: both sides or toward one, which ClusteredSpacing's toward names, or by a map of one's own.
SPACINGS = {
    direction: {"uniform": "Uniform",
                "both": "Clustered toward both sides",
                low: f"Clustered toward the {low} side",
                high: f"Clustered toward the {high} side",
                "mapped": "Mapped by a function of one's own"}
    for direction, (low, high) in {"x": ("west", "east"), "y": ("south", "north")}.items()}
#: The package's spatial discretizations. A setup may be beyond one: unsupported() says why.
DISCRETIZATIONS = {
    "mac2": "MAC2: staggered grid, second order",
    "mac4": "MAC4: staggered grid, fourth order",
    "dgsem": "DGSEM: spectral elements",
}
#: MAC2's convection schemes: central differences, the central and upwind blend, and the
#: TVD limiters.
CONVECTIONS = {
    "central": "Central: second order",
    "blend": "Blend: central and upwind",
    "van_leer": "VanLeer: TVD limiter",
    "koren": "Koren: TVD limiter",
    "minmod": "Minmod: TVD limiter",
    "superbee": "Superbee: TVD limiter",
    "mc": "MC: monotonized central limiter",
}
#: The package's time schemes. simulate's own default is AB2; the page and its script take
#: RK3CN, as the package's README does.
TIME_SCHEMES = {
    "euler": "Euler: forward, first order",
    "ab2": "AB2: Adams–Bashforth, second order",
    "rk3": "RK3: Runge–Kutta, third order",
    "rk3cn": "RK3CN: Runge–Kutta with Crank–Nicolson viscosity",
}
BOOLEAN = {False: "No", True: "Yes"}
#: The differentially heated cavity's floor and ceiling: insulated, or conducting heat
#: perfectly, as DifferentiallyHeatedCavity's ends has them.
ENDS = {"insulated": "Insulated", "conducting": "Conducting, at T = 1/2 − x"}


@dataclass(frozen=True)
class Options:
    """A flow setup as the visitor picks it. Choices that do not apply are ignored.

    The problem is the cavity, whose sides the visitor sets, or one of the package's own
    problems, whose type sets the rest but the discretization: the backward-facing step,
    with an inlet channel ahead of it or without, the differentially heated cavity,
    Rayleigh–Bénard convection, in a box or periodic along x, and the turbulent channel and
    backward-facing step, which a k-ε model closes: the channel any of the page's, and the
    step the one with wall functions; and the two immiscible fluids of a phase field: the
    static drop, walled or periodic, of the fluid around it or of two fluids, the capillary
    wave, the rising bubble and the Rayleigh–Taylor instability; of a volume fraction or a
    conservative level set: the static drop, the rising bubble and the dam break.

    In the cavity, a moving north wall is the lid, which slides at the lid speed; a moving
    wall on another side slides at a speed of its own. The flow may carry a scalar c, with
    a condition of its own on each side, which may push the flow by its buoyancy; and a
    second scalar T beside it, with conditions and a buoyancy of its own. The fluid's
    viscosity and density come after the scalars, on which their choices depend: a flow
    without a scalar may be turbulent, closed by a k-ε model."""

    problem: str = "cavity"
    inlet: bool = False
    periodic: bool = False
    ends: str = "insulated"
    two_fluids: bool = False
    interface: str = "phase_field"
    south: str = "no_slip"
    east: str = "no_slip"
    north: str = "moving"
    west: str = "no_slip"
    ramp: bool = False
    scalar: bool = False
    scalar_south: str = "dirichlet"
    scalar_east: str = "dirichlet"
    scalar_north: str = "dirichlet"
    scalar_west: str = "dirichlet"
    source: bool = False
    initial: bool = False
    buoyancy: bool = False
    second_scalar: bool = False
    second_scalar_south: str = "dirichlet"
    second_scalar_east: str = "dirichlet"
    second_scalar_north: str = "dirichlet"
    second_scalar_west: str = "dirichlet"
    second_scalar_buoyancy: bool = False
    viscosity: str = "constant"
    density: str = "constant"
    discretization: str = "mac2"
    convection: str = "central"
    time_scheme: str = "rk3cn"
    x_spacing: str = "uniform"
    y_spacing: str = "uniform"

    @property
    def lid(self) -> bool:
        return self.problem == "cavity" and self.north == "moving"

    @property
    def turbulent(self) -> bool:
        """Whether a turbulence model closes the flow's Reynolds-averaged equations: the
        visitor's in the cavity, the type's in a turbulent problem of the package."""
        return self.viscosity in TURBULENCE_MODELS or self.problem in TURBULENT_PROBLEMS

    @property
    def low_re(self) -> bool:
        """Whether a low-Reynolds-number k-ε model closes the flow, which resolves the viscous
        sublayer at the walls in place of wall functions."""
        return self.viscosity in LOW_RE_MODELS

    @property
    def resolving(self) -> bool:
        """Whether the turbulence model resolves the viscous sublayer at the walls, in place of
        wall functions."""
        return self.viscosity in RESOLVING_MODELS

    @property
    def decaying(self) -> bool:
        """Whether the turbulence of a model that resolves the viscous sublayer decays away: in
        the cavity's laminar flow, at LidDrivenCavity()'s Re = 100, where no inflow brings it in."""
        return (self.resolving and self.problem == "cavity"
                and not any(self.condition(side) == "inflow" for side in SIDES))

    @property
    def turbulent_convection(self) -> bool:
        """Whether a turbulence model closes the differentially heated cavity's flow: Betts &
        Bokhari's tall cavity, as the package's example sets it up."""
        return self.problem == "heated_cavity" and self.viscosity in TURBULENCE_MODELS

    @property
    def blocks(self) -> bool:
        """Whether a solid block lies in the flow: below the step's inlet channel, or below
        the channel ahead of the turbulent step."""
        return (self.problem == "step" and self.inlet) or self.problem == "turbulent_step"

    @property
    def immiscible(self) -> bool:
        """Whether the setup is one of the package's flows of two immiscible fluids."""
        return self.problem in PHASE_PROBLEMS

    @property
    def phase(self) -> bool:
        """Whether a phase field φ tells the two fluids apart."""
        return self.immiscible and self.interface == "phase_field"

    @property
    def vof(self) -> bool:
        """Whether a volume fraction c tells the two fluids apart."""
        return self.immiscible and self.interface == "vof"

    @property
    def level_set(self) -> bool:
        """Whether a conservative level set ψ tells the two fluids apart."""
        return self.immiscible and self.interface == "level_set"

    @property
    def tracked(self) -> bool:
        """Whether the package's VolumeTracking tells the two fluids apart: a volume fraction
        or a conservative level set, which MAC2 carries by schemes of their own."""
        return self.vof or self.level_set

    @property
    def fluids(self) -> bool:
        """Whether the fluids have densities and viscosities of their own, as TwoFluids gives
        them: in the rising bubble, the Rayleigh–Taylor instability and the dam break, and in
        the static drop where the visitor picks two fluids."""
        return (self.problem in ("rising_bubble", "rayleigh_taylor", "dam_break")
                or self.problem == "static_drop" and self.two_fluids)

    @property
    def temperature(self) -> bool:
        """Whether the setup is one of the package's flows that buoyancy drives, whose
        type carries a temperature T."""
        return self.problem in BUOYANT_PROBLEMS

    def condition(self, side: str) -> str:
        """The velocity's condition on a side: the visitor's in the cavity, the type's in a
        problem of the package."""
        if self.problem == "cavity":
            return getattr(self, side)
        if self.problem in ("step", "turbulent_step"):
            return _STEP_SIDES[side]
        if self.problem == "turbulent_channel" and side in ("east", "west"):
            return "periodic"
        if self.problem == "rayleigh_benard" and self.periodic and side in ("east", "west"):
            return "periodic"
        if self.problem == "static_drop" and self.periodic:
            return "periodic"
        if self.problem == "capillary_wave":
            return "periodic" if side in ("east", "west") else "free_slip"
        if self.problem == "rising_bubble" and side in ("east", "west"):
            return "free_slip"
        if self.problem == "rayleigh_taylor" and side in ("east", "west"):
            return "periodic"
        return "no_slip"

    def scalar_condition(self, side: str) -> str:
        return getattr(self, f"scalar_{side}")

    def second_scalar_condition(self, side: str) -> str:
        return getattr(self, f"second_scalar_{side}")

    @property
    def cavity_walls(self) -> bool:
        """Whether the sides are the cavity's walls, the only ones LidDrivenCavity has: at
        rest but for the lid, which the package's problems keep at rest too."""
        if self.problem != "cavity":
            return all(self.condition(side) == "no_slip" for side in SIDES)
        return (self.south, self.east, self.north, self.west) == (
            "no_slip", "no_slip", "moving", "no_slip")


OPTION_NAMES = tuple(f.name for f in fields(Options))
#: The options that apply to the package's problems as to the cavity: the discretization.
_NUMERICAL = ("discretization", "convection", "time_scheme", "x_spacing", "y_spacing")

#: Setups to start from, each a flow the package solves, by what the sidebar shows.
EXAMPLES = {
    "Lid-driven cavity": Options(),
    "Lid-driven cavity, lid ramped up from rest": Options(ramp=True),
    "Channel from an inflow to an outflow": Options(east="outflow", north="no_slip",
                                                    west="inflow"),
    "Couette flow, periodic along x": Options(east="periodic", west="periodic"),
    "Layer over a moving wall, periodic along x": Options(south="moving", east="periodic",
                                                          north="free_slip", west="periodic"),
    "Lid-driven cavity carrying a scalar between two walls": Options(
        scalar=True, scalar_east="neumann", scalar_west="neumann"),
    "Channel heated from one wall": Options(
        east="outflow", north="no_slip", west="inflow", scalar=True, scalar_east="neumann",
        scalar_north="neumann"),
    "Mixed convection in a lid-driven cavity": Options(
        scalar=True, scalar_east="neumann", scalar_west="neumann", buoyancy=True),
    "Cavity heated from the side": Options(
        north="no_slip", scalar=True, scalar_south="neumann", scalar_north="neumann",
        buoyancy=True),
    "Temperature and concentration in a cavity heated from the side": Options(
        north="no_slip", scalar=True, scalar_south="neumann", scalar_north="neumann",
        buoyancy=True, second_scalar=True, second_scalar_south="neumann",
        second_scalar_north="neumann", second_scalar_buoyancy=True),
    "Layer heated from below, periodic along x": Options(
        east="periodic", north="no_slip", west="periodic", scalar=True, scalar_east="periodic",
        scalar_west="periodic", initial=True, buoyancy=True),
    "Turbulent tall cavity heated from the side": Options(
        problem="heated_cavity", ends="conducting", viscosity="launder_sharma",
        x_spacing="both", y_spacing="both"),
    "Static drop of two fluids, held by its surface tension": Options(
        problem="static_drop", two_fluids=True),
    "Rising bubble": Options(problem="rising_bubble"),
    "Dam break": Options(problem="dam_break", interface="vof", convection="van_leer"),
    "Bingham plastic in a lid-driven cavity": Options(viscosity="bingham"),
    "Power-law fluid in a lid-driven cavity": Options(viscosity="power_law"),
    "Lid-driven cavity of a density the scalar carries": Options(
        scalar=True, scalar_south="neumann", scalar_east="neumann", scalar_north="neumann",
        scalar_west="neumann", initial=True, density="scalar"),
}


def _without(choices: dict, *keys) -> dict:
    return {key: value for key, value in choices.items() if key not in keys}


def choices(name: str, options: Options) -> Optional[dict]:
    """The choices for one option, given the options before it, or None where it does not apply.

    A problem of the package sets all but its discretization itself: the step may have an
    inlet channel, Rayleigh–Bénard convection and the static drop may be periodic, the static
    drop may be of two fluids, and it and the rising bubble a phase field or a volume fraction,
    the turbulent channel takes
    any of the turbulence models, and the turbulent step the k-ε model with wall functions,
    the only one of them that TurbulentBackwardStep takes. A solid block, below the step's
    inlet channel or ahead of the turbulent step, takes the explicit time schemes only, RK3
    first, as the package's README has it, and uniform cells, on whose grid lines its edges
    lie. A volume fraction takes uniform cells too, square ones, as MAC2 tracks it
    on them only. In the cavity, a periodic side pairs with the side across from it: north is
    periodic exactly when south is, and west exactly when east is. A scalar is periodic on
    the sides where the flow is, and only there. A second scalar goes beside the first. A
    turbulence model closes a flow without a scalar: the page leaves out the eddy
    viscosity's part in a scalar's diffusion. The density may follow the first scalar where
    there is one, and stays constant where a scalar's buoyancy pushes the flow and in a
    turbulent flow.
    """
    if name == "problem":
        return PROBLEMS
    if name == "inlet":
        return BOOLEAN if options.problem == "step" else None
    if name == "periodic":
        return BOOLEAN if options.problem in ("rayleigh_benard", "static_drop") else None
    if name == "two_fluids":
        return BOOLEAN if options.problem == "static_drop" else None
    if name == "interface":
        return ({key: INTERFACES[key] for key in _PROBLEM_INTERFACES[options.problem]}
                if options.immiscible else None)
    if name == "ends":
        return ENDS if options.problem == "heated_cavity" else None
    if name == "viscosity" and options.problem == "heated_cavity":
        # The models that resolve the viscous sublayer, as the package's example of Betts &
        # Bokhari's tall cavity takes them: wall functions carry no heat to the walls
        return {"constant": VISCOSITIES["constant"],
                **{model: VISCOSITIES[model] for model in RESOLVING_MODELS}}
    if name == "viscosity" and options.problem in TURBULENT_PROBLEMS:
        return {model: VISCOSITIES[model] for model in _PROBLEM_MODELS[options.problem]}
    if options.problem != "cavity" and name in OPTION_NAMES and name not in _NUMERICAL:
        return None
    if name in ("south", "east"):
        return CONDITIONS
    if name in ("north", "west"):
        if options.condition(OPPOSITE[name]) == "periodic":
            return {"periodic": CONDITIONS["periodic"]}
        return _without(CONDITIONS, "periodic")
    if name == "ramp":
        return BOOLEAN if options.lid else None
    if name == "viscosity":
        if options.scalar:
            return _without(VISCOSITIES, *TURBULENCE_MODELS)
        # Beyond an inflow next to a wall the package's k-ε model can take an eddy viscosity
        # without bound, from ε extrapolated to near zero, and SST's flow from an inflow to an
        # outflow never settles, its residual staying near 0.1, so an inflow leaves both out
        if any(options.condition(side) == "inflow" for side in SIDES):
            return _without(VISCOSITIES, "k_epsilon", "sst")
        return VISCOSITIES
    if name == "scalar":
        return BOOLEAN
    if name.startswith("scalar_") and name.removeprefix("scalar_") in SIDES:
        if not options.scalar:
            return None
        if options.condition(name.removeprefix("scalar_")) == "periodic":
            return {"periodic": SCALAR_CONDITIONS["periodic"]}
        return _without(SCALAR_CONDITIONS, "periodic")
    if name == "second_scalar":
        return BOOLEAN if options.scalar else None
    if name.startswith("second_scalar_") and name.removeprefix("second_scalar_") in SIDES:
        if not (options.scalar and options.second_scalar):
            return None
        if options.condition(name.removeprefix("second_scalar_")) == "periodic":
            return {"periodic": SCALAR_CONDITIONS["periodic"]}
        return _without(SCALAR_CONDITIONS, "periodic")
    if name == "second_scalar_buoyancy":
        return BOOLEAN if options.scalar and options.second_scalar else None
    if name == "density":
        # The Boussinesq approximation keeps the density constant but in the weight, and a
        # turbulence model takes a constant density
        if options.buoyancy or options.second_scalar_buoyancy or options.turbulent:
            return {"constant": DENSITIES["constant"]}
        return DENSITIES if options.scalar else _without(DENSITIES, "scalar")
    if name == "discretization":
        return DISCRETIZATIONS
    if name == "time_scheme":
        if options.turbulent_convection:
            # The package's example's step, which the explicit schemes, held to the cells
            # 0.0026 wide at the walls, would take far shorter
            return {"rk3cn": TIME_SCHEMES["rk3cn"]}
        if options.blocks:
            return {"rk3": TIME_SCHEMES["rk3"], **_without(TIME_SCHEMES, "rk3", "rk3cn")}
        return TIME_SCHEMES
    if name == "convection":
        return CONVECTIONS
    if name in ("x_spacing", "y_spacing"):
        if options.blocks or options.tracked:
            return {"uniform": SPACINGS[name[0]]["uniform"]}
        if options.turbulent_convection:
            # The sublayers on all four walls need fine cells there
            return {"both": SPACINGS[name[0]]["both"]}
        if name == "y_spacing" and options.problem == "turbulent_channel" and options.resolving:
            # A model that resolves the viscous sublayer needs fine cells at both walls
            return {"both": SPACINGS["y"]["both"]}
        return SPACINGS[name[0]]
    if name in ("source", "initial", "buoyancy"):
        return BOOLEAN if options.scalar else None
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
#: Every value each option that is not yes or no can take, in any setup.
_ALL_VALUES = {"problem": PROBLEMS} | {side: CONDITIONS for side in SIDES} | {
    "ends": ENDS, "interface": INTERFACES, "viscosity": VISCOSITIES, "density": DENSITIES, "discretization": DISCRETIZATIONS,
    "convection": CONVECTIONS,
    "time_scheme": TIME_SCHEMES,
    "x_spacing": SPACINGS["x"], "y_spacing": SPACINGS["y"]} | {
    f"scalar_{side}": SCALAR_CONDITIONS for side in SIDES} | {
    f"second_scalar_{side}": SCALAR_CONDITIONS for side in SIDES}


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
        elif value in _ALL_VALUES[name]:
            found[name] = value
    return found


# ── the setup in a file ──────────────────────────────────────────────────────

#: What a setup file says it is, and the version of its layout.
CONFIG_KIND = "IncompressibleCFD model equations setup"
CONFIG_VERSION = 1


def to_config(options: Options) -> str:
    """The setup as a JSON file: every choice by name, those that do not apply at their
    defaults, so that the file names the setup whatever the page's defaults become."""
    options = normalise(options)
    return json.dumps({"kind": CONFIG_KIND, "version": CONFIG_VERSION,
                       "setup": {name: getattr(options, name) for name in OPTION_NAMES}},
                      indent=2, ensure_ascii=False) + "\n"


def from_config(text: str | bytes) -> Options:
    """The setup a JSON file names, as the page offers it. Unlike an address, which opens
    what it can, a file that is not a setup file, or names a choice the page does not
    have, raises a ValueError that says what is wrong with it. A choice the file leaves
    out takes its default, and one ruled out by the others falls back as the sidebar has it.
    """
    try:
        found = json.loads(text)
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError(f"The file is not JSON: {error}.") from None
    if not isinstance(found, dict) or found.get("kind") != CONFIG_KIND:
        raise ValueError(f'The file is not a setup file: it should say "kind": "{CONFIG_KIND}".')
    if found.get("version") != CONFIG_VERSION:
        raise ValueError(f"The file is a setup file of version {found.get('version')!r}; "
                         f"the page reads version {CONFIG_VERSION}.")
    setup = found.get("setup")
    if not isinstance(setup, dict):
        raise ValueError('The file has no "setup" of choices.')
    unknown = sorted(set(setup) - set(OPTION_NAMES))
    if unknown:
        raise ValueError("The page has no choice called " + ", ".join(map(repr, unknown)) + ".")
    for name, value in setup.items():
        if isinstance(getattr(Options(), name), bool):
            if not isinstance(value, bool):
                raise ValueError(f"The choice {name!r} is true or false, not {value!r}.")
        elif not isinstance(value, str) or value not in _ALL_VALUES[name]:
            raise ValueError(f"The choice {name!r} is one of "
                             + ", ".join(map(repr, _ALL_VALUES[name])) + f", not {value!r}.")
    return normalise(Options(**setup))


def all_options(**fixed) -> Iterator[Options]:
    """Every distinct setup the choices allow, with the options named in fixed at the
    values given where they apply."""
    defaults = Options()

    def extend(values: dict, index: int) -> Iterator[Options]:
        if index == len(OPTION_NAMES):
            yield Options(**values)
            return
        name = OPTION_NAMES[index]
        allowed = choices(name, replace(defaults, **values))
        if allowed is None:
            allowed = [getattr(defaults, name)]
        elif name in fixed:
            allowed = [fixed[name]] if fixed[name] in allowed else []
        for value in allowed:
            yield from extend({**values, name: value}, index + 1)

    yield from extend({}, 0)


# ── equations ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Symbol:
    """A symbol of the equations and where its value comes from.

    julia is "Name:keyword" for a keyword of a constructor or function, or one that a
    constructor takes through its kw... to a field of its type, "Name.field" for a field of
    a type, given as its positional argument, or "IncompressibleCFD.method" for a method of
    the package that a problem of one's own may extend. The equations are nondimensional,
    so a symbol has no unit.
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


SYMBOL_U_LID = Symbol(r"U_{\mathrm{lid}}", "speed of the lid", "LidDrivenCavity:ulid")
SYMBOL_T = Symbol("t", "time, up to `tend` for a run that does not go to a steady state",
                  "simulate:tend")
SYMBOL_LID_SPEED = Symbol("U(t)", "speed of the lid at time $t$", "IncompressibleCFD.lid_speed")
SYMBOL_U = Symbol(r"\mathbf{u} = (u, v)", "velocity")
SYMBOL_P = Symbol("p", "pressure divided by the density")
SYMBOL_NU = Symbol(r"\nu", "kinematic viscosity", "IncompressibleCFD.viscosity")
#: The left side of the momentum balance and the pressure force, which every flow shares.
_MOMENTUM = (r"\frac{\partial \mathbf{u}}{\partial t} + "
             r"\nabla \cdot (\mathbf{u} \otimes \mathbf{u}) = -\nabla p + ")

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


SYMBOL_C = Symbol("c", "scalar the flow carries, such as a temperature or a concentration",
                  "WithScalars.scalars")
SYMBOL_SECOND = Symbol("T", "second scalar the flow carries, such as a temperature beside "
                       "the concentration $c$", "WithScalars.scalars")
SYMBOL_GRAVITY = Symbol(r"\mathbf{g} = (g_x, g_y)", "gravity", "Buoyancy:gravity")


def _two(o: Options) -> bool:
    """Whether the flow carries two scalars, whose symbols then carry their names."""
    return o.scalar and o.second_scalar


def _scalars(o: Options) -> tuple[str, ...]:
    """The names of the scalars the flow carries: c, and T beside it."""
    return ("c", "T") if _two(o) else ("c",) if o.scalar else ()


def _buoyant(o: Options, name: str) -> bool:
    return o.buoyancy if name == "c" else o.second_scalar_buoyancy


def _diffusivity(o: Options, name: str) -> Symbol:
    if not _two(o):
        return Symbol(r"\kappa", "diffusivity of the scalar", "Scalar:diffusivity")
    return Symbol(rf"\kappa_{name}", f"diffusivity of ${name}$", "Scalar:diffusivity")


def _buoyancy(o: Options, name: str) -> tuple[str, tuple[Symbol, ...]]:
    """The buoyancy of a scalar, the Boussinesq approximation's body force, with its symbols."""
    beta = rf"\beta_{name}" if _two(o) else r"\beta"
    of = f" of ${name}$" if _two(o) else ""
    return (rf" - {beta}\, ({name} - {name}_{{\mathrm{{ref}}}})\, \mathbf{{g}}",
            (SYMBOL_C if name == "c" else SYMBOL_SECOND,
             Symbol(beta, f"expansion coefficient{of}: the density falls by ${beta}$ per unit "
                    f"of ${name}$", "Buoyancy:expansion"),
             Symbol(rf"{name}_{{\mathrm{{ref}}}}",
                    f"reference value of the scalar ${name}$, at "
                    "which it does not push the flow", "Buoyancy:reference"),
             SYMBOL_GRAVITY))


def _buoyancy_text(o: Options) -> str:
    """What the momentum balance says of the scalars' buoyancy, where one pushes the flow."""
    names = [name for name in _scalars(o) if _buoyant(o, name)]
    if len(names) == 2:
        return (" The scalars $c$ and $T$ push the flow by their buoyancy, the Boussinesq "
                "approximation: its density varies with them only in the weight, and the "
                "pressure takes up the weight's constant part. Each scalar's "
                "`Scalar(buoyancy = Buoyancy(expansion = …, gravity = (gx, gy), "
                "reference = …))` sets its own; the defaults, $\\beta_c = \\beta_T = 1$, "
                "$\\mathbf{g} = (0, -1)$ and $c_{\\mathrm{ref}} = T_{\\mathrm{ref}} = 0$, make "
                "the force $c + T$ along $y$. Expansion coefficients of opposite signs, as heat "
                "and salt have in the sea, push opposite ways.")
    if not names:
        return ""
    [name] = names
    beta = rf"\beta_{name}" if _two(o) else r"\beta"
    return (f" The scalar ${name}$ pushes the flow by its buoyancy, the Boussinesq "
            f"approximation: its density varies with ${name}$ only in the weight, and the "
            "pressure takes up the weight's constant part. "
            "`Scalar(buoyancy = Buoyancy(expansion = …, gravity = (gx, gy), "
            f"reference = …))` sets it; the defaults, ${beta} = 1$, "
            f"$\\mathbf{{g}} = (0, -1)$ and ${name}_{{\\mathrm{{ref}}}} = 0$, make the force "
            f"${name}$ along $y$. `DifferentiallyHeatedCavity` and `RayleighBenard` set up "
            "natural convection with this buoyancy, in free-fall units of their own.")


#: For each viscosity model: its equation, its symbols, and what sets it.
_VISCOSITY = {
    "prescribed": (
        r"\nu = f_\nu(x, y, t)",
        (Symbol(r"f_\nu(x, y, t)", "viscosity the model prescribes", "PrescribedViscosity.f"),),
        "`PrescribedViscosity((x, y, t) -> f; bounds = …)` sets it, whose `bounds` give the "
        "default time step only."),
    "power_law": (
        r"\nu = \min\left(\max\left(K \dot{\gamma}^{\,n - 1}, \nu_{\mathrm{min}}\right), "
        r"\nu_{\mathrm{max}}\right)",
        (Symbol("K", "consistency of the power law", "PowerLaw:consistency"),
         Symbol("n", "index of the power law: shear-thinning below 1, shear-thickening above",
                "PowerLaw:index"),
         Symbol(r"(\nu_{\mathrm{min}}, \nu_{\mathrm{max}})", "bounds of the viscosity",
                "PowerLaw:bounds")),
        "`PowerLaw(consistency = …, index = …, bounds = …)` sets it, the Ostwald–de Waele law. "
        "A shear-thinning fluid needs a finite $\\nu_{\\mathrm{max}}$: its viscosity is "
        "infinite where it does not shear."),
    "bingham": (
        r"\nu = \nu_{\mathrm{p}} + \tau_{\mathrm{y}}\, "
        r"\frac{1 - e^{-m \dot{\gamma}}}{\dot{\gamma}}",
        (Symbol(r"\nu_{\mathrm{p}}", "plastic viscosity", "Bingham:viscosity"),
         Symbol(r"\tau_{\mathrm{y}}", "yield stress divided by the density",
                "Bingham:yield_stress"),
         Symbol("m", "regularization parameter", "Bingham:regularization")),
        "`Bingham(viscosity = …, yield_stress = …, regularization = …)` sets it, regularized as "
        "Papanastasiou (1987) has it: where $\\dot{\\gamma} \\gg 1/m$ the stress is "
        "$\\tau_{\\mathrm{y}} + \\nu_{\\mathrm{p}} \\dot{\\gamma}$, Bingham's law, and where "
        "the fluid barely moves the viscosity rises to "
        "$\\nu_{\\mathrm{p}} + m \\tau_{\\mathrm{y}}$."),
    "carreau": (
        r"\nu = \nu_\infty + (\nu_0 - \nu_\infty) "
        r"\left[1 + (\lambda \dot{\gamma})^2\right]^{(n_{\mathrm{C}} - 1)/2}",
        (Symbol(r"\nu_0", "viscosity at zero shear", "Carreau:zero_shear"),
         Symbol(r"\nu_\infty", "viscosity at infinite shear", "Carreau:infinite_shear"),
         Symbol(r"\lambda", "relaxation time", "Carreau:time"),
         Symbol(r"n_{\mathrm{C}}", "index of the Carreau fluid, at most 1", "Carreau:index")),
        "`Carreau(zero_shear = …, infinite_shear = …, time = …, index = …)` sets it."),
}
SYMBOL_STRAIN = Symbol(r"\mathbf{S}(\mathbf{u})", "rate of strain")
SYMBOL_STRAIN_RATE = Symbol(r"\dot{\gamma}", "strain rate; in a simple shear "
                            "$\\mathbf{u} = (\\dot{\\gamma} y, 0)$, $\\dot{\\gamma}$ itself")
_STRAIN = (r"\mathbf{S}(\mathbf{u}) = \frac{1}{2} "
           r"(\nabla \mathbf{u} + \nabla \mathbf{u}^{\mathrm{T}})")
SYMBOL_CAVITY_RE = Symbol(r"\mathrm{Re}", "Reynolds number, $\\vert U_{\\mathrm{lid}} \\vert\\,L "
                          "/ \\nu$", "LidDrivenCavity:Re")

# The k-ε model (Launder & Spalding 1974), as the package's KEpsilon has it
SYMBOL_EDDY_VISCOSITY = Symbol(r"\nu_t", "eddy viscosity of the turbulence model",
                               "IncompressibleCFD.eddy_viscosity")
SYMBOL_K = Symbol("k", "turbulent kinetic energy, per unit mass")
SYMBOL_EPSILON = Symbol(r"\varepsilon", "rate at which the turbulent kinetic energy dissipates")
SYMBOL_PRODUCTION = Symbol("P_k", "production of $k$ by the shear of the mean flow")
SYMBOL_C_MU = Symbol(r"C_\mu", "constant of the eddy viscosity", "KEpsilon:Cμ")
#: How the page names each turbulence model.
_MODEL_NAMES = {"k_epsilon": "the k-ε model",
                "launder_sharma": "Launder & Sharma's low-Reynolds-number k-ε model",
                "chien": "Chien's low-Reynolds-number k-ε model",
                "k_omega": "Wilcox's k-ω model", "sst": "Menter's k-ω SST model",
                "spalart_allmaras": "the Spalart–Allmaras model"}

# The low-Reynolds-number k-ε models (Launder & Sharma 1974, Chien 1982), as the package's
# LaunderSharmaKEpsilon and ChienKEpsilon have them
SYMBOL_DISSIPATION_LESS = Symbol(r"\tilde{\varepsilon}", "rate at which the turbulent kinetic "
                                 "energy dissipates, less its value at the wall, so that it "
                                 "vanishes there: the model's field ε")
SYMBOL_DAMPING = Symbol(r"f_\mu, f_2", "damping functions of the eddy viscosity and of the "
                        "destruction of $\\tilde{\\varepsilon}$")
SYMBOL_RE_T = Symbol(r"\mathrm{Re}_t", "Reynolds number of the turbulence")
SYMBOL_HESSIAN = Symbol(r"\vert \nabla \nabla \mathbf{u} \vert^2", "sum of the squares of the "
                        "second derivatives of the velocity's components")
SYMBOL_WALL_DISTANCE = Symbol("d", "distance from the nearest no-slip wall, infinite where there "
                              "is none")
SYMBOL_Y_PLUS = Symbol("y^+", "$d$ in wall units")
SYMBOL_FRICTION = Symbol(r"u_\tau", "friction velocity at the nearest point of the nearest wall")
SYMBOL_ALONG_WALL = Symbol("u_t, n", "velocity along that wall, and the distance from it")


def _model_type(o: Options) -> str:
    """The package's type of the setup's turbulence model."""
    return TURBULENCE_TYPES[o.viscosity]


def _dissipation(o: Options) -> str:
    """The field of dissipation the setup's model carries: ε, or ε̃, which vanishes at a wall."""
    return r"\tilde{\varepsilon}" if o.low_re else r"\varepsilon"


def _constants(o: Options) -> tuple[Symbol, ...]:
    """The constants of the setup's k-ε model, each a keyword of its type."""
    t = _model_type(o)
    return (Symbol(r"C_\mu", SYMBOL_C_MU.meaning, f"{t}:Cμ"),
            Symbol("C_1", "constant of the production of the rate of dissipation", f"{t}:C1"),
            Symbol("C_2", "constant of the destruction of the rate of dissipation", f"{t}:C2"),
            Symbol(r"\sigma_k", "turbulent Prandtl number of $k$", f"{t}:σk"),
            Symbol(r"\sigma_\varepsilon", "turbulent Prandtl number of the rate of dissipation",
                   f"{t}:σε"))
SYMBOL_VELOCITY_SCALE = Symbol("U", "velocity scale of the problem",
                               "IncompressibleCFD.velocity_scale")


#: For each density model: its equation, its symbol, and what sets it.
_DENSITY = {
    "prescribed": (
        r"\rho = f_\rho(x, y, t)",
        Symbol(r"f_\rho(x, y, t)", "density the model prescribes", "PrescribedDensity.f"),
        "`WithDensity(problem, PrescribedDensity((x, y, t) -> f; bounds = …))` sets it, whose "
        "`bounds` give the default time step only. A density the flow does not carry "
        "conserves no mass unless the flow runs along its contours."),
    "scalar": (
        r"\rho = f_\rho(c)",
        Symbol(r"f_\rho(c)", "density as a function of the scalar", "ScalarDensity.f"),
        "`WithDensity(problem, ScalarDensity(c -> f; bounds = …))` sets it from the scalars' "
        "values at the point, named as in `WithScalars`, so that the flow carries it. With "
        "$\\rho = c$ and no diffusivity, the scalar obeys "
        "$\\partial \\rho / \\partial t + \\mathbf{u} \\cdot \\nabla \\rho = 0$, the mass "
        "balance of an incompressible fluid."),
}
SYMBOL_RHO = Symbol(r"\rho", "density relative to the reference density", "WithDensity.model")


def _mass_and_momentum(o: Options) -> Section:
    buoyancy, symbols = "", ()
    for name in _scalars(o):
        if _buoyant(o, name):
            term, brought = _buoyancy(o, name)
            buoyancy += term
            symbols += tuple(symbol for symbol in brought if symbol not in symbols)
    after = _buoyancy_text(o)
    head = (SYMBOL_U, SYMBOL_P, SYMBOL_T)
    size = (Symbol("L_x", "width of the rectangle", "LidDrivenCavity:Lx"),
            Symbol("L_y", "height of the rectangle", "LidDrivenCavity:Ly"))
    text = ("An incompressible fluid fills the rectangle $(0, L_x) \\times (0, L_y)$. Its mass "
            "and momentum balance as the Navier–Stokes equations, with the convective term "
            "in divergence form, as the package discretizes it. `simulate` solves them, to a "
            "steady state or up to a time `tend`.")
    if o.viscosity == "constant":
        viscous = r"\nu \nabla^2 \mathbf{u}"
        equations = [r"\nu = \frac{|U_{\mathrm{lid}}|}{\mathrm{Re}}"]
        viscosity_symbols = (SYMBOL_NU, SYMBOL_CAVITY_RE, SYMBOL_U_LID)
        before = ("The equations are nondimensional: lengths are in units of the $L$ in "
                  "$\\mathrm{Re}$, so with $L_x = 1$ the Reynolds number is based on the width "
                  "of the cavity. $U_{\\mathrm{lid}}$ sets $\\nu$ even where no wall moves.")
    elif o.turbulent:
        text += (" The flow is turbulent: $\\mathbf{u}$ and $p$ are its Reynolds averages, and "
                 "the eddy viscosity $\\nu_t$ of a turbulence model joins the fluid's viscosity "
                 "in the stress $2 (\\nu + \\nu_t) \\mathbf{S}$, as Boussinesq's hypothesis has "
                 "it.")
        viscous = r"\nabla \cdot [2 (\nu + \nu_t)\, \mathbf{S}(\mathbf{u})]"
        equations = [_STRAIN, r"\nu = \frac{|U_{\mathrm{lid}}|}{\mathrm{Re}}"]
        viscosity_symbols = (SYMBOL_NU, SYMBOL_EDDY_VISCOSITY, SYMBOL_STRAIN, SYMBOL_CAVITY_RE,
                             SYMBOL_U_LID)
        before = ("The equations are nondimensional: lengths are in units of the $L$ in "
                  "$\\mathrm{Re}$, which sets the fluid's own viscosity $\\nu$. "
                  f"`WithViscosity(problem, {_model_type(o)}())` gives the problem "
                  f"{_MODEL_NAMES[o.viscosity]}, [eq:Turbulence model]. Its eddy viscosity "
                  "models the Reynolds stress but for the stress's isotropic part"
                  + _isotropic(o) + ", which $p$ takes up.")
    else:
        model, model_symbols, sets = _VISCOSITY[o.viscosity]
        by_flow = o.viscosity != "prescribed"
        text += (" The viscosity varies, so the viscous term is the divergence of the stress "
                 + ("$2 \\nu \\mathbf{S}$, $\\nu$ varying with the strain rate $\\dot{\\gamma}$."
                    if by_flow else "$2 \\nu \\mathbf{S}$, $\\nu$ varying in space and time."))
        viscous = r"\nabla \cdot [2 \nu\, \mathbf{S}(\mathbf{u})]"
        equations = [_STRAIN + (r", \quad \dot{\gamma} = \sqrt{2\, \mathbf{S} : \mathbf{S}}"
                                if by_flow else ""), model]
        viscosity_symbols = (Symbol(r"\nu", "kinematic viscosity", "WithViscosity.model"),
                             SYMBOL_STRAIN, *((SYMBOL_STRAIN_RATE,) if by_flow else ()),
                             *model_symbols)
        before = ("The equations are nondimensional. `WithViscosity(problem, model)` gives the "
                  "problem its viscosity: " + sets + " `LidDrivenCavity(Re = …)` then sets "
                  "only the problem's reference viscosity, the one in its Reynolds number.")
    forces = r"-\nabla p + " + viscous
    density_symbols: tuple[Symbol, ...] = ()
    if o.density != "constant":
        equation, symbol, sets = _DENSITY[o.density]
        text += (" The density $\\rho$ varies, so the pressure and viscous forces accelerate "
                 "each part of the fluid in inverse proportion to its density.")
        forces = rf"\frac{{1}}{{\rho}} \left({forces}\right)"
        equations.append(equation)
        density_symbols = (SYMBOL_RHO, symbol)
        before += (" $\\rho$ is relative to a reference density, by which $p$ and $\\nu$ are "
                   "divided. " + sets)
    return Section(
        "Mass and momentum", text,
        (r"\nabla \cdot \mathbf{u} = 0",
         r"\frac{\partial \mathbf{u}}{\partial t} + "
         r"\nabla \cdot (\mathbf{u} \otimes \mathbf{u}) = " + forces + buoyancy,
         *equations),
        (*head, *viscosity_symbols, *density_symbols, *size, *symbols),
        before + after,
    )


def _transport(o: Options, name: str) -> str:
    """The transport equation of a scalar: c's with its source, where it has one."""
    source = " + s(x, y, t)" if name == "c" and o.source else ""
    return (rf"\frac{{\partial {name}}}{{\partial t}} + \nabla \cdot (\mathbf{{u}}\, {name}) = "
            rf"{_diffusivity(o, name).tex} \nabla^2 {name}" + source)


def _scalar_transport(o: Options) -> Section:
    symbols = [SYMBOL_C, _diffusivity(o, "c")]
    if o.source:
        symbols.append(Symbol("s(x, y, t)", "source of the scalar $c$", "Scalar:source"))
    if _two(o):
        symbols += [SYMBOL_SECOND, _diffusivity(o, "T")]
        after = "A run to a steady state waits for the scalars to settle too."
        if o.source:
            after = "`source` gives the source $s$ of $c$ as a function `(x, y, t) -> s`. " + after
        if o.buoyancy and o.second_scalar_buoyancy:
            roles = "Both push the flow by their buoyancy, in the momentum balance above."
        elif o.buoyancy or o.density == "scalar":
            roles = ("$c$ " + ("pushes the flow by its buoyancy" if o.buoyancy else
                               "sets the density")
                     + ", in the momentum balance above, and $T$ is passive.")
        elif o.second_scalar_buoyancy:
            roles = ("$T$ pushes the flow by its buoyancy, in the momentum balance above, and "
                     "$c$ is passive.")
        else:
            roles = "Both are passive: the flow is the same with them or without."
        return Section(
            "Scalar transport",
            "Two scalars, $c$ and $T$, such as a concentration and a temperature, ride on the "
            "flow and diffuse. `WithScalars(problem, (; c, T))` adds them to the problem, each a "
            "`Scalar(diffusivity = …, bcs = …)` with a diffusivity, a source and conditions of "
            "its own. " + roles,
            (_transport(o, "c"), _transport(o, "T")), tuple(symbols), after)
    after = "A run to a steady state waits for the scalar to settle too."
    if o.source:
        after = "`source` gives $s$ as a function `(x, y, t) -> s`. " + after
    return Section(
        "Scalar transport",
        "A scalar $c$, such as a temperature or a concentration, rides on the flow and "
        "diffuses. `WithScalars(problem, (; c = Scalar(diffusivity = …, bcs = …)))` adds it "
        "to the problem; each scalar has a diffusivity, a source and conditions of its own, "
        "and the page shows up to two. "
        + ("It pushes the flow by its buoyancy, in the momentum balance above." if o.buoyancy
           else "It sets the density, in the momentum balance above." if o.density == "scalar"
           else "It is passive: the flow is the same with it or without."),
        (_transport(o, "c"),), tuple(symbols), after)


def _initial_condition(o: Options) -> Section:
    text = "The flow starts at rest: `LidDrivenCavity` has no initial velocity of its own."
    if o.lid:
        text += (" The lid speeds up from rest, [eq:Lid speed]." if o.ramp else
                 " The lid starts at full speed at once.")
    equations = [r"\mathbf{u}(x, y, 0) = \mathbf{0}"]
    symbols = []
    if _two(o) and o.initial:
        text += (" $c$ starts at $c_0$, which `initial` gives as a function `(x, y) -> c`, and "
                 "$T$ at zero, as `Scalar` has it without an `initial` value.")
        equations += [r"c(x, y, 0) = c_0(x, y)", r"T(x, y, 0) = 0"]
        symbols.append(Symbol("c_0(x, y)", "initial value of the scalar $c$", "Scalar:initial"))
    elif _two(o):
        text += " Both scalars start at zero, as `Scalar` has them without an `initial` value."
        equations += [r"c(x, y, 0) = 0", r"T(x, y, 0) = 0"]
    elif o.scalar and o.initial:
        text += " The scalar starts at $c_0$, which `initial` gives as a function `(x, y) -> c`."
        equations.append(r"c(x, y, 0) = c_0(x, y)")
        symbols.append(Symbol("c_0(x, y)", "initial value of the scalar $c$", "Scalar:initial"))
    elif o.scalar:
        text += " The scalar starts at zero, as `Scalar` has it without an `initial` value."
        equations.append(r"c(x, y, 0) = 0")
    if o.turbulent:
        start_text, start, start_symbols = _turbulence_start(o, r"\min(L_x, L_y)")
        text += start_text
        equations += start
        symbols += start_symbols
    return Section("Initial condition", text, tuple(equations), tuple(symbols))


def _turbulence_start(o: Options, smaller: str) -> tuple[str, list[str], list[Symbol]]:
    """The text, equations and symbols of the model's fields as they start without
    `initial` values, smaller being the rectangle's smaller side."""
    e = _dissipation(o)
    k0 = r"k_0 = \frac{3}{2} (0.05\, U)^2"
    scales = [SYMBOL_VELOCITY_SCALE, Symbol(r"\ell", f"the rectangle's smaller side, ${smaller}$")]
    if o.viscosity == "spalart_allmaras":
        return ((" $\\tilde{\\nu}$ starts uniform, at the k-ε models' eddy viscosity of a "
                 "turbulence intensity of 5% of the velocity scale $U$ and a length of 7% of "
                 "the rectangle's smaller side $\\ell$, as `SpalartAllmaras` has it without "
                 "`initial` values."),
                [r"\tilde{\nu}(x, y, 0) = \tilde{\nu}_0, \quad \tilde{\nu}_0 = 0.09^{1/4} "
                 r"\sqrt{k_0}\, 0.07\, \ell, \quad " + k0],
                [Symbol(r"\tilde{\nu}_0", "initial value of $\\tilde{\\nu}$",
                        f"{_model_type(o)}:initial"),
                 Symbol("k_0", "turbulent kinetic energy of the intensity of 5%"), *scales])
    if o.viscosity in K_OMEGA_MODELS:
        return ((" $k$ and $\\omega$ start uniform, at a turbulence intensity of 5% of the "
                 "velocity scale $U$ and a length of 7% of the rectangle's smaller side "
                 f"$\\ell$, as `{_model_type(o)}` has them without `initial` values; with the "
                 "wall treatment the cells next to a no-slip wall start at its $\\omega$, "
                 "[eq:Wall treatment]." if _walls(o) else
                 " $k$ and $\\omega$ start uniform, at a turbulence intensity of 5% of the "
                 "velocity scale $U$ and a length of 7% of the rectangle's smaller side "
                 f"$\\ell$, as `{_model_type(o)}` has them without `initial` values."),
                [r"k(x, y, 0) = k_0, \quad \omega(x, y, 0) = \omega_0",
                 k0 + r", \quad \omega_0 = \frac{\sqrt{k_0}}{(\beta^*)^{1/4}\, 0.07\, \ell}"],
                [Symbol(r"k_0, \omega_0", "initial values of $k$ and $\\omega$",
                        f"{_model_type(o)}:initial"), *scales,
                 Symbol(r"\beta^*", "constant of the destruction of $k$",
                        f"{_model_type(o)}:βstar")])
    return ((f" $k$ and ${e}$ start uniform, at a turbulence intensity of 5% of the "
             "velocity scale $U$ and a length of 7% of the rectangle's smaller side $\\ell$, as "
             f"`{_model_type(o)}` has them without `initial` values."),
            [rf"k(x, y, 0) = k_0, \quad {e}(x, y, 0) = {e}_0",
             r"k_0 = \frac{3}{2} (0.05\, U)^2, \quad "
             + e + r"_0 = \frac{C_\mu^{3/4} k_0^{3/2}}{0.07\, \ell}"],
            [Symbol(rf"k_0, {e}_0", f"initial values of $k$ and ${e}$",
                    f"{_model_type(o)}:initial"),
             SYMBOL_VELOCITY_SCALE,
             Symbol(r"\ell", f"the rectangle's smaller side, ${smaller}$"),
             _constants(o)[0]])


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
                      "$\\oint \\, \\mathbf{u} \\cdot \\mathbf{n}\\,\\mathrm{d}s = 0$: "
                      "the solver drops whatever net inflow they have.")
    return Section("Boundary conditions", text, tuple(equations), tuple(symbols), after)


def _scalar_condition(o: Options, name: str, side: str) -> str:
    return o.scalar_condition(side) if name == "c" else o.second_scalar_condition(side)


def _scalar_side_equation(o: Options, side: str,
                          name: str = "c") -> tuple[str, tuple[Symbol, ...]]:
    """A scalar's condition on one side, with the symbols it brings."""
    across, at, letter = _SIDE[side]
    along = _along(side)
    where = rf" \qquad \mathrm{{at}}\ {across} = {at}"
    condition = _scalar_condition(o, name, side)
    if condition == "dirichlet":
        value = rf"{name}_{{\mathrm{{{letter}}}}}"
        return (rf"{name} = {value}({along}, t){where}",
                (Symbol(value, f"value of ${name}$ on the {side} side", "Dirichlet.value"),))
    if condition == "neumann":
        flux = (rf"q_{{{name},\mathrm{{{letter}}}}}" if _two(o)
                else rf"q_{{\mathrm{{{letter}}}}}")
        # The derivative along the outward normal, which points toward decreasing x or y
        # on the west and south sides
        sign = "-" if at == "0" else ""
        return (rf"{sign}\frac{{\partial {name}}}{{\partial {across}}} = {flux}({along}, t)"
                + where,
                (Symbol(flux, f"derivative of ${name}$ along the outward normal of the {side} "
                        "side; zero for an insulated wall", "Neumann.derivative"),))
    ends = ("(x, 0, t)", "(x, L_y, t)") if across == "y" else ("(0, y, t)", "(L_x, y, t)")
    return rf"{name}{ends[0]} = {name}{ends[1]}", ()


def _scalar_boundary_conditions(o: Options) -> Section:
    equations, symbols = [], []
    for name in _scalars(o):
        for side in SIDES:
            if _scalar_condition(o, name, side) == "periodic" and side in ("north", "west"):
                continue
            equation, brought = _scalar_side_equation(o, side, name)
            equations.append(equation)
            symbols += brought
    kinds = {_scalar_condition(o, name, side) for name in _scalars(o)
             for side in SIDES} - {"periodic"}
    text = ("Each side takes a condition for the scalar too, given as `Scalar(bcs = (; south, "
            "east, north, west))`: `Dirichlet` sets its value, `Neumann` its derivative along "
            "the outward normal, and `Periodic` goes where the flow is periodic, and only there.")
    if _two(o):
        text = ("Each side takes a condition for each scalar too, given as its `Scalar(bcs = "
                "(; south, east, north, west))`: `Dirichlet` sets its value, `Neumann` its "
                "derivative along the outward normal, and `Periodic` goes where the flow is "
                "periodic, and only there.")
    if kinds:
        codes = {"dirichlet": "`Dirichlet((s, t) -> c)`", "neumann": "`Neumann((s, t) -> q)`"}
        text += (" A value or a derivative may vary along the side and in time, as in "
                 + _and([codes[kind] for kind in sorted(kinds)]) + ".")
    return Section("Scalar boundary conditions", text, tuple(equations), tuple(symbols))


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


# ── turbulence ───────────────────────────────────────────────────────────────

def _walls(o: Options) -> list[str]:
    """The sides that are no-slip walls, at rest or moving along themselves, where the k-ε
    model takes its wall functions, and where a low-Reynolds-number model's k and ε̃
    vanish."""
    return [side for side in SIDES if o.condition(side) in ("no_slip", "moving")]


def _turbulence_model(o: Options) -> Section:
    if o.low_re:
        return _low_re_model(o)
    if o.viscosity in K_OMEGA_MODELS:
        return _k_omega_model(o)
    if o.viscosity == "spalart_allmaras":
        return _spalart_allmaras_model(o)
    return Section(
        "Turbulence model",
        "The standard k-ε model of Launder & Spalding (1974) closes the Reynolds-averaged "
        "equations: the turbulent kinetic energy $k$ and its rate of dissipation $\\varepsilon$ "
        "ride on the mean flow and diffuse, the shear of the mean flow produces them, and they "
        "set the eddy viscosity $\\nu_t$.",
        (r"\frac{\partial k}{\partial t} + \nabla \cdot (\mathbf{u}\, k) = \nabla \cdot "
         r"\left[\left(\nu + \frac{\nu_t}{\sigma_k}\right) \nabla k\right] + P_k - \varepsilon",
         r"\frac{\partial \varepsilon}{\partial t} + \nabla \cdot (\mathbf{u}\, \varepsilon) = "
         r"\nabla \cdot \left[\left(\nu + \frac{\nu_t}{\sigma_\varepsilon}\right) \nabla "
         r"\varepsilon\right] + \frac{\varepsilon}{k} \left(C_1 P_k - C_2 \varepsilon\right)",
         r"\nu_t = C_\mu \frac{k^2}{\varepsilon}, \quad P_k = \nu_t \dot{\gamma}^2, \quad "
         r"\dot{\gamma} = \sqrt{2\, \mathbf{S} : \mathbf{S}}"),
        (SYMBOL_K, SYMBOL_EPSILON, SYMBOL_EDDY_VISCOSITY, SYMBOL_PRODUCTION, SYMBOL_STRAIN_RATE,
         *_constants(o)),
        "`KEpsilon(Cμ = …, C1 = …, C2 = …, σk = …, σε = …)` sets the constants, by default "
        "Launder & Spalding's: $C_\\mu = 0.09$, $C_1 = 1.44$, $C_2 = 1.92$, $\\sigma_k = 1$ and "
        "$\\sigma_\\varepsilon = 1.3$. The model is for turbulence at high Reynolds numbers, "
        "fully developed.")


#: For each low-Reynolds-number model: who wrote it and as whom the package takes it, its
#: destruction of k besides ε̃ and its term in the equation of ε̃, its damping functions, the
#: defaults of its C1 and C2, and the symbols its terms bring.
_LOW_RE = {
    "launder_sharma": (
        "Launder & Sharma's (1974)", "as OpenFOAM's `LaunderSharmaKE` has it",
        r"2 \nu |\nabla \sqrt{k}|^2", r" + 2 \nu \nu_t \vert \nabla \nabla \mathbf{u} \vert^2",
        r"f_\mu = \exp\left(-\frac{3.4}{(1 + \mathrm{Re}_t / 50)^2}\right), \quad "
        r"f_2 = 1 - 0.3 \exp(-\mathrm{Re}_t^2)",
        ("1.44", "1.92"), (SYMBOL_HESSIAN,)),
    "chien": (
        "Chien's (1982)", "as NASA's Turbulence Modeling Resource specifies it",
        r"\frac{2 \nu k}{d^2}", r" - \frac{2 \nu \tilde{\varepsilon}}{d^2}\, e^{-y^+ / 2}",
        r"f_\mu = 1 - e^{-0.0115\, y^+}, \quad "
        r"f_2 = 1 - \frac{0.4}{1.8} \exp\left(-\left(\frac{\mathrm{Re}_t}{6}\right)^2\right)",
        ("1.35", "1.8"), (SYMBOL_WALL_DISTANCE, SYMBOL_Y_PLUS)),
}
def _resolved(o: Options) -> str:
    """Where the grid of a model that resolves the viscous sublayer has to resolve it."""
    example = ("tall cavity takes `MAC2(Nx, 8Nx; x = ClusteredSpacing(2.0), "
               "y = ClusteredSpacing(2.0))`" if o.turbulent_convection else
               "channel takes `MAC2(4, Ny; y = ClusteredSpacing(2.5))`")
    return ("The model needs the centres of the cells next to a wall at $y^+$ of about 1 or "
            f"less, which cells clustered at the walls give: the package's example of the "
            f"{example}.")


def _low_re_model(o: Options) -> Section:
    who, how, destruction, source, _, (c1, c2), brought = _LOW_RE[o.viscosity]
    return Section(
        "Turbulence model",
        f"{who} low-Reynolds-number k-ε model closes the Reynolds-averaged equations down to "
        f"the walls, {how}: the turbulent kinetic energy $k$ and $\\tilde{{\\varepsilon}}$, "
        "its rate of dissipation less the rate's value at the wall, ride on the mean flow and "
        "diffuse, the shear of the mean flow produces them, and they set the eddy viscosity "
        "$\\nu_t$. Both vanish on a no-slip wall, where the damping functions, [eq:Damping "
        "functions], and the terms in $\\nu$ alone carry the model across the viscous "
        "sublayer, in place of wall functions.",
        (r"\frac{\partial k}{\partial t} + \nabla \cdot (\mathbf{u}\, k) = \nabla \cdot "
         r"\left[\left(\nu + \frac{\nu_t}{\sigma_k}\right) \nabla k\right] + P_k - "
         r"\tilde{\varepsilon} - " + destruction,
         r"\frac{\partial \tilde{\varepsilon}}{\partial t} + \nabla \cdot (\mathbf{u}\, "
         r"\tilde{\varepsilon}) = \nabla \cdot \left[\left(\nu + "
         r"\frac{\nu_t}{\sigma_\varepsilon}\right) \nabla \tilde{\varepsilon}\right] + "
         r"\frac{\tilde{\varepsilon}}{k} \left(C_1 P_k - C_2 f_2 \tilde{\varepsilon}\right)"
         + source,
         r"\nu_t = C_\mu f_\mu \frac{k^2}{\tilde{\varepsilon}}, \quad P_k = \nu_t "
         r"\dot{\gamma}^2, \quad \dot{\gamma} = \sqrt{2\, \mathbf{S} : \mathbf{S}}"),
        (SYMBOL_K, SYMBOL_DISSIPATION_LESS, SYMBOL_EDDY_VISCOSITY, SYMBOL_PRODUCTION,
         SYMBOL_STRAIN_RATE, SYMBOL_DAMPING, *brought, *_constants(o)),
        f"`{_model_type(o)}(Cμ = …, C1 = …, C2 = …, σk = …, σε = …)` sets the constants, by "
        f"default $C_\\mu = 0.09$, $C_1 = {c1}$, $C_2 = {c2}$, $\\sigma_k = 1$ and "
        "$\\sigma_\\varepsilon = 1.3$.")


def _damping_functions(o: Options) -> Section:
    """A low-Reynolds-number model's damping functions, by which it reaches the walls."""
    damping = _LOW_RE[o.viscosity][4]
    re_t = r"\mathrm{Re}_t = \frac{k^2}{\nu \tilde{\varepsilon}}"
    symbols = (SYMBOL_DAMPING, SYMBOL_RE_T, SYMBOL_K, SYMBOL_DISSIPATION_LESS)
    resolved = _resolved(o) if _walls(o) else ""
    if o.viscosity == "launder_sharma":
        return Section(
            "Damping functions",
            "Next to a wall the turbulence's Reynolds number $\\mathrm{Re}_t$ falls, and the "
            "damping functions with it: $f_\\mu$ damps the eddy viscosity, and $f_2$ the "
            "destruction of $\\tilde{\\varepsilon}$. Of the dissipation, "
            "$\\tilde{\\varepsilon} + 2 \\nu |\\nabla \\sqrt{k}|^2$, the second part "
            "takes over at the wall, where $k$ grows as the square of the distance from it.",
            (damping, re_t), symbols, resolved)
    return Section(
        "Damping functions",
        "The damping functions carry the model across the viscous sublayer: $f_\\mu$ damps the "
        "eddy viscosity by the distance $d$ from the nearest no-slip wall in wall units, $y^+$, "
        "and $f_2$ the destruction of $\\tilde{\\varepsilon}$ by the turbulence's Reynolds "
        "number $\\mathrm{Re}_t$. $y^+$ takes the friction velocity $u_\\tau$ at the nearest "
        "point of the nearest wall, from the derivative there of the velocity along it.",
        (damping, re_t + r", \quad y^+ = \frac{u_\tau d}{\nu}, \quad "
         r"u_\tau = \sqrt{\nu \left|\frac{\partial u_t}{\partial n}\right|}"),
        symbols + (SYMBOL_Y_PLUS, SYMBOL_WALL_DISTANCE, SYMBOL_FRICTION, SYMBOL_ALONG_WALL,
                   SYMBOL_NU),
        "Far from the walls the terms in $d$ fade, and $f_\\mu$ goes to 1. " + resolved
        + " Chien's model takes $u_\\tau$ from the three cells nearest a wall, so it needs at "
        "least 4 cells across the walls." if resolved else
        "Without a no-slip wall $d = \\infty$: the terms in $d$ vanish and $f_\\mu = 1$.")


# The k-ω models (Wilcox 2006, Menter 1994) and Spalart & Allmaras's (1992) model, as the
# package's KOmega, KOmegaSST and SpalartAllmaras have them after NASA's Turbulence Modeling
# Resource
SYMBOL_OMEGA = Symbol(r"\omega", "specific rate of dissipation of the turbulent kinetic energy, "
                      "per unit of $k$")
SYMBOL_NU_TILDE = Symbol(r"\tilde{\nu}", "working viscosity of the model, which is $\\nu_t$ "
                         "away from the walls")
SYMBOL_VORTICITY = Symbol(r"\Omega", "magnitude of the vorticity, "
                          "$\\vert \\partial v / \\partial x - \\partial u / \\partial y \\vert$")
SYMBOL_CROSS = Symbol(r"\nabla k \cdot \nabla \omega", "cross-diffusion's product of the "
                      "gradients of $k$ and $\\omega$")


def _fields(o: Options) -> tuple[str, ...]:
    """The fields the setup's turbulence model carries, as the page writes them."""
    if o.viscosity == "spalart_allmaras":
        return (r"\tilde{\nu}",)
    if o.viscosity in K_OMEGA_MODELS:
        return ("k", r"\omega")
    return ("k", _dissipation(o))


def _named_fields(o: Options) -> str:
    """The model's fields, as a sentence names them."""
    return " and ".join(f"${field}$" for field in _fields(o))


def _keyword(o: Options, name: str) -> str:
    return f"{_model_type(o)}:{name}"


def _toward_wall(o: Options) -> str:
    """How a k-ω model's fields meet a no-slip wall, where the flow has one."""
    return (" $k$ vanishes on a no-slip wall, and $\\omega$ grows without bound toward it, "
            "[eq:Wall treatment]." if _walls(o) else "")


def _k_omega_model(o: Options) -> Section:
    t = _model_type(o)
    if o.viscosity == "k_omega":
        return Section(
            "Turbulence model",
            "Wilcox's (2006) k-ω model closes the Reynolds-averaged equations down to the walls, "
            "as NASA's Turbulence Modeling Resource specifies it: the turbulent kinetic energy "
            "$k$ and its specific rate of dissipation $\\omega$ ride on the mean flow and "
            "diffuse, the shear of the mean flow produces them, and they set the eddy viscosity "
            "$\\nu_t$, whose stress limiter $\\hat{\\omega}$ holds it down where the shear is "
            "strong." + _toward_wall(o),
            (r"\frac{\partial k}{\partial t} + \nabla \cdot (\mathbf{u}\, k) = \nabla \cdot "
             r"\left[\left(\nu + \sigma_k \frac{k}{\omega}\right) \nabla k\right] + P_k - "
             r"\beta^* k \omega",
             r"\frac{\partial \omega}{\partial t} + \nabla \cdot (\mathbf{u}\, \omega) = "
             r"\nabla \cdot \left[\left(\nu + \sigma_\omega \frac{k}{\omega}\right) \nabla "
             r"\omega\right] + \alpha \frac{\omega}{\hat{\omega}} \dot{\gamma}^2 - \beta_0 "
             r"\omega^2 + \frac{\sigma_d}{\omega} \nabla k \cdot \nabla \omega",
             r"\nu_t = \frac{k}{\hat{\omega}}, \quad \hat{\omega} = \max\left(\omega, "
             r"C_{\mathrm{lim}} \frac{\dot{\gamma}}{\sqrt{\beta^*}}\right), \quad P_k = \nu_t "
             r"\dot{\gamma}^2, \quad \dot{\gamma} = \sqrt{2\, \mathbf{S} : \mathbf{S}}",
             r"\sigma_d = \sigma_{d0} \quad (\nabla k \cdot \nabla \omega > 0), \qquad "
             r"\sigma_d = 0 \quad (\nabla k \cdot \nabla \omega \leq 0)"),
            (SYMBOL_K, SYMBOL_OMEGA, SYMBOL_EDDY_VISCOSITY,
             Symbol(r"\hat{\omega}", "$\\omega$ held up by the stress limiter"),
             SYMBOL_PRODUCTION, SYMBOL_STRAIN_RATE, SYMBOL_CROSS,
             Symbol(r"\sigma_d", "coefficient of the cross-diffusion"),
             Symbol(r"\beta^*", "constant of the destruction of $k$", f"{t}:βstar"),
             Symbol(r"\beta_0", "constant of the destruction of $\\omega$", f"{t}:β0"),
             Symbol(r"\alpha", "constant of the production of $\\omega$", f"{t}:γ"),
             Symbol(r"\sigma_k, \sigma_\omega", "coefficients of the turbulent diffusion of $k$ "
                    "and of $\\omega$", f"{t}:σk"),
             Symbol(r"\sigma_{d0}", "constant of the cross-diffusion", f"{t}:σd0"),
             Symbol(r"C_{\mathrm{lim}}", "constant of the stress limiter", f"{t}:Clim")),
            "The model's constants are set by `KOmega(βstar = …, β0 = …, γ = …, σk = …, "
            "σω = …, σd0 = …, Clim = …)`, by default Wilcox's: $\\beta^* = 0.09$, "
            "$\\beta_0 = 0.0708$, $\\alpha = 13/25$, $\\sigma_k = 3/5$, $\\sigma_\\omega = 1/2$, "
            "$\\sigma_{d0} = 1/8$ and $C_{\\mathrm{lim}} = 7/8$. In two dimensions $\\beta_0$ "
            "takes no vortex-stretching factor. `KOmega(production_limiter = true)` limits the "
            "production of $k$ to $20 \\beta^* \\omega k$, the Resource's Wilcox2006-klim.")
    blended = (r"\phi = F_1 \phi_1 + (1 - F_1) \phi_2 \quad \text{for } \phi = \sigma_k, "
               r"\sigma_\omega, \beta, \alpha, \quad \alpha_i = \frac{\beta_i}{\beta^*} - "
               r"\frac{\sigma_{\omega i} \varkappa^2}{\sqrt{\beta^*}}")
    return Section(
        "Turbulence model",
        "Menter's (1994) shear-stress transport (SST) model closes the Reynolds-averaged "
        "equations down to the walls, as NASA's Turbulence Modeling Resource specifies it: "
        "Wilcox's (1988) k-ω model near the walls, blended by $F_1$ into the k-ε model written "
        "for $\\omega$ away from them. The turbulent kinetic energy $k$ and its specific rate "
        "of dissipation $\\omega$ ride on the mean flow and diffuse, the shear of the mean flow "
        "produces them, and they set the eddy viscosity $\\nu_t$, which $F_2$ limits in "
        "boundary layers so that the shear stress follows Bradshaw's relation." + _toward_wall(o),
        (r"\frac{\partial k}{\partial t} + \nabla \cdot (\mathbf{u}\, k) = \nabla \cdot "
         r"\left[(\nu + \sigma_k \nu_t) \nabla k\right] + P_k - \beta^* k \omega",
         r"\frac{\partial \omega}{\partial t} + \nabla \cdot (\mathbf{u}\, \omega) = "
         r"\nabla \cdot \left[(\nu + \sigma_\omega \nu_t) \nabla \omega\right] + \alpha "
         r"\dot{\gamma}^2 - \beta \omega^2 + 2 (1 - F_1) \frac{\sigma_{\omega 2}}{\omega} "
         r"\nabla k \cdot \nabla \omega",
         r"\nu_t = \frac{a_1 k}{\max(a_1 \omega, \Omega F_2)}, \quad P_k = \min(\nu_t "
         r"\dot{\gamma}^2, 20 \beta^* \omega k), \quad \dot{\gamma} = \sqrt{2\, \mathbf{S} : "
         r"\mathbf{S}}",
         blended,
         r"F_1 = \tanh\left(\min\left[\max\left(\frac{\sqrt{k}}{\beta^* \omega d}, "
         r"\frac{500 \nu}{d^2 \omega}\right), \frac{4 \sigma_{\omega 2} k}{\mathrm{CD}\, d^2}"
         r"\right]^4\right), \quad \mathrm{CD} = \max\left(\frac{2 \sigma_{\omega 2}}{\omega} "
         r"\nabla k \cdot \nabla \omega, 10^{-20}\right)",
         r"F_2 = \tanh\left(\max\left(\frac{2 \sqrt{k}}{\beta^* \omega d}, \frac{500 \nu}"
         r"{d^2 \omega}\right)^2\right)"),
        (SYMBOL_K, SYMBOL_OMEGA, SYMBOL_EDDY_VISCOSITY, SYMBOL_PRODUCTION, SYMBOL_STRAIN_RATE,
         SYMBOL_VORTICITY, SYMBOL_CROSS,
         Symbol(r"F_1, F_2", "blending functions, 1 near the walls and 0 away from them"),
         Symbol(r"\mathrm{CD}", "positive part of the cross-diffusion"),
         SYMBOL_WALL_DISTANCE, SYMBOL_NU,
         Symbol(r"\phi_1, \phi_2", "a coefficient's values near the walls and away from them"),
         Symbol(r"\sigma_{k1}, \sigma_{k2}", "coefficients of the turbulent diffusion of $k$",
                f"{t}:σk1"),
         Symbol(r"\sigma_{\omega 1}, \sigma_{\omega 2}", "coefficients of the turbulent "
                "diffusion of $\\omega$", f"{t}:σω2"),
         Symbol(r"\beta_1, \beta_2", "constants of the destruction of $\\omega$", f"{t}:β1"),
         Symbol(r"\alpha_1, \alpha_2", "coefficients of the production of $\\omega$"),
         Symbol(r"\beta^*", "constant of the destruction of $k$", f"{t}:βstar"),
         Symbol(r"\varkappa", "von Kármán's constant", f"{t}:κ"),
         Symbol("a_1", "constant of Bradshaw's relation", f"{t}:a1")),
        "The model's constants are set by `KOmegaSST(σk1 = …, σω1 = …, β1 = …, σk2 = …, "
        "σω2 = …, β2 = …, βstar = …, κ = …, a1 = …)`, by default Menter's: $\\sigma_{k1} = 0.85$, "
        "$\\sigma_{\\omega 1} = 0.5$, $\\beta_1 = 0.075$, $\\sigma_{k2} = 1$, "
        "$\\sigma_{\\omega 2} = 0.856$, $\\beta_2 = 0.0828$, $\\beta^* = 0.09$, "
        "$\\varkappa = 0.41$ and $a_1 = 0.31$. The production of $k$ is limited, as the "
        "Resource recommends: `KOmegaSST(production_limiter = false)` takes "
        "$P_k = \\nu_t \\dot{\\gamma}^2$. Away from every wall, $d = \\infty$, $F_1$ and $F_2$ "
        "vanish.")


def _spalart_allmaras_model(o: Options) -> Section:
    t = _model_type(o)
    return Section(
        "Turbulence model",
        "Spalart & Allmaras's (1992) one-equation model closes the Reynolds-averaged equations "
        "down to the walls, as NASA's Turbulence Modeling Resource specifies it: a working "
        "viscosity $\\tilde{\\nu}$ rides on the mean flow and diffuses, the vorticity produces "
        "it and the nearness of a wall destroys it, and it sets the eddy viscosity $\\nu_t$. "
        "It vanishes on a no-slip wall, where the model's functions, [eq:Model functions], "
        "carry it across the viscous sublayer.",
        (r"\frac{\partial \tilde{\nu}}{\partial t} + \nabla \cdot (\mathbf{u}\, \tilde{\nu}) "
         r"= c_{b1} (1 - f_{t2}) \tilde{S} \tilde{\nu} - \left(c_{w1} f_w - \frac{c_{b1}}"
         r"{\varkappa^2} f_{t2}\right) \left(\frac{\tilde{\nu}}{d}\right)^2 + "
         r"\frac{1}{\sigma_{\tilde{\nu}}} \left[\nabla \cdot ((\nu + \tilde{\nu}) \nabla "
         r"\tilde{\nu}) + c_{b2} |\nabla \tilde{\nu}|^2\right]",
         r"\nu_t = \tilde{\nu} f_{v1}, \quad c_{w1} = \frac{c_{b1}}{\varkappa^2} + "
         r"\frac{1 + c_{b2}}{\sigma_{\tilde{\nu}}}"),
        (SYMBOL_NU_TILDE, SYMBOL_EDDY_VISCOSITY,
         Symbol(r"\tilde{S}", "vorticity the model takes, modified near the walls"),
         Symbol(r"f_{v1}, f_w, f_{t2}", "the model's functions"),
         SYMBOL_WALL_DISTANCE,
         Symbol(r"c_{b1}, c_{b2}", "constants of the production and of the diffusion of "
                "$\\tilde{\\nu}$", f"{t}:cb1"),
         Symbol(r"c_{w1}", "constant of the destruction of $\\tilde{\\nu}$"),
         Symbol(r"\sigma_{\tilde{\nu}}", "coefficient of the diffusion of $\\tilde{\\nu}$",
                f"{t}:σ"),
         Symbol(r"\varkappa", "von Kármán's constant", f"{t}:κ")),
        "The model's constants are set by `SpalartAllmaras(cb1 = …, σ = …, cb2 = …, κ = …, "
        "cw2 = …, cw3 = …, cv1 = …, ct3 = …, ct4 = …)`, by default Spalart & Allmaras's: "
        "$c_{b1} = 0.1355$, $\\sigma_{\\tilde{\\nu}} = 2/3$, $c_{b2} = 0.622$, "
        "$\\varkappa = 0.41$, $c_{w2} = 0.3$, $c_{w3} = 2$, $c_{v1} = 7.1$, $c_{t3} = 1.2$ "
        "and $c_{t4} = 0.5$; `ct3 = 0` is the Resource's SA-noft2.")


def _wall_treatment(o: Options) -> Section:
    """How a k-ω model's ω meets a no-slip wall."""
    beta = r"\beta_0" if o.viscosity == "k_omega" else r"\beta_1"
    return Section(
        "Wall treatment",
        "In the viscous sublayer $\\omega$ grows toward a no-slip wall as $6 \\nu / (\\beta "
        "y^2)$, $y$ being the distance from it: infinite on the wall itself, which so takes no "
        "condition on $\\omega$. The cells next to each no-slip wall take that value at their "
        "centres instead, as OpenFOAM's condition on $\\omega$ does.",
        (rf"\omega_p = \frac{{6 \nu}}{{{beta}\, y_p^2}}",),
        (Symbol(r"\omega_p", "$\\omega$ in the cells next to the wall"),
         Symbol("y_p", "distance from the wall of the centres of the cells next to it, half "
                "their width"),
         Symbol(beta, "constant of the destruction of $\\omega$",
                _keyword(o, "β0" if o.viscosity == "k_omega" else "β1")),
         SYMBOL_NU),
        f"`{_model_type(o)}(wall_treatment = true)`, the default, takes it; codes that set "
        "$\\omega$ on the wall itself take Menter's $60 \\nu / (\\beta_1 \\Delta y_1^2)$ "
        "there instead. " + _resolved(o))


def _spalart_allmaras_functions(o: Options) -> Section:
    """The functions by which Spalart–Allmaras reaches the walls."""
    t = _model_type(o)
    after = (_resolved(o) if _walls(o) else
             "Without a no-slip wall $d = \\infty$: $\\bar{S}$ and the destruction vanish.")
    return Section(
        "Model functions",
        "The model's functions carry $\\tilde{\\nu}$ across the viscous sublayer by the ratio "
        "$\\chi$ of $\\tilde{\\nu}$ to the fluid's viscosity and by the distance $d$ from the "
        "nearest no-slip wall: $f_{v1}$ damps the eddy viscosity, $\\bar{S}$ adds to the "
        "vorticity near a wall, $f_w$ shapes the destruction, and $f_{t2}$ keeps $\\tilde{\\nu}$ "
        "from growing out of a laminar flow. Where $\\bar{S} < -c_2 \\Omega$ the Resource's "
        "limiter keeps $\\tilde{S}$ positive.",
        (r"f_{v1} = \frac{\chi^3}{\chi^3 + c_{v1}^3}, \quad f_{v2} = 1 - \frac{\chi}{1 + \chi "
         r"f_{v1}}, \quad \chi = \frac{\tilde{\nu}}{\nu}",
         r"\tilde{S} = \Omega + \bar{S} \quad (\bar{S} \geq -c_2 \Omega), \quad \bar{S} = "
         r"\frac{\tilde{\nu} f_{v2}}{\varkappa^2 d^2}",
         r"\tilde{S} = \Omega + \frac{\Omega (c_2^2 \Omega + c_3 \bar{S})}{(c_3 - 2 c_2) "
         r"\Omega - \bar{S}} \quad (\bar{S} < -c_2 \Omega)",
         r"f_w = g \left(\frac{1 + c_{w3}^6}{g^6 + c_{w3}^6}\right)^{1/6}, \quad g = r + "
         r"c_{w2} (r^6 - r), \quad r = \min\left(\frac{\tilde{\nu}}{\tilde{S} \varkappa^2 d^2}"
         r", 10\right)",
         r"f_{t2} = c_{t3} \exp(-c_{t4} \chi^2)"),
        (Symbol(r"f_{v1}, f_{v2}", "functions of the eddy viscosity and of $\\bar{S}$"),
         Symbol(r"\chi", "ratio of $\\tilde{\\nu}$ to $\\nu$"),
         SYMBOL_NU_TILDE, SYMBOL_NU, SYMBOL_VORTICITY,
         Symbol(r"\bar{S}", "part of $\\tilde{S}$ that the nearness of a wall adds"),
         Symbol("f_w, g, r", "function of the destruction, and its arguments"),
         Symbol(r"f_{t2}", "function that keeps a laminar flow laminar"),
         SYMBOL_WALL_DISTANCE,
         Symbol(r"c_{v1}", "constant of the eddy viscosity's damping", f"{t}:cv1"),
         Symbol(r"c_2, c_3", "constants of the limiter of $\\tilde{S}$, 0.7 and 0.9"),
         Symbol(r"c_{w2}, c_{w3}", "constants of the destruction", f"{t}:cw2"),
         Symbol(r"c_{t3}, c_{t4}", "constants of $f_{t2}$", f"{t}:ct3"),
         Symbol(r"\varkappa", "von Kármán's constant", f"{t}:κ")),
        after)


def _near_wall(o: Options) -> Section:
    """How the model reaches the walls: by the damping functions of a low-Reynolds-number
    model, the k-ω models' wall treatment, the functions of Spalart–Allmaras, or the k-ε
    model's wall functions."""
    if o.low_re:
        return _damping_functions(o)
    if o.viscosity in K_OMEGA_MODELS:
        return _wall_treatment(o)
    if o.viscosity == "spalart_allmaras":
        return _spalart_allmaras_functions(o)
    return _wall_functions(o)


def _has_near_wall(o: Options) -> bool:
    """Whether the page sets out how the model reaches the walls: a low-Reynolds-number
    model's damping functions and Spalart–Allmaras's functions always, which far from the
    walls take d = ∞; the wall functions and the wall treatment where there is a wall."""
    return o.low_re or o.viscosity == "spalart_allmaras" or bool(_walls(o))


def _wall_functions(o: Options) -> Section:
    return Section(
        "Wall functions",
        "A grid that resolves the flow away from the walls is too coarse for the thin viscous "
        "sublayer at a no-slip wall. The cells next to one take instead the log law, "
        "$u^+ = \\ln(E y^+) / \\varkappa$, the velocity $u^+$ and the distance from the wall "
        "$y^+$ being in wall units: from their $k$, it sets the wall's shear stress $\\tau_w$, "
        "and their production of $k$ and their $\\varepsilon$.",
        (r"\tau_w = \frac{\varkappa\, u_* (u_p - u_w)}{\ln(E y^*)}, \quad "
         r"u_* = C_\mu^{1/4} \sqrt{k_p}, \quad y^* = \frac{u_* y_p}{\nu}",
         r"P_{k,p} = \frac{\tau_w u_*}{\varkappa y_p}, \quad "
         r"\varepsilon_p = \frac{C_\mu^{3/4} k_p^{3/2}}{\varkappa y_p}",
         r"y_{\mathrm{lam}} = \frac{\ln(E y_{\mathrm{lam}})}{\varkappa}"),
        (Symbol(r"\tau_w", "shear stress on the wall, divided by the density",
                "IncompressibleCFD.wall_shear_stress"),
         Symbol("u_*", "friction velocity of the log law"),
         Symbol("u_p", "velocity along the wall at the centres of the cells next to it"),
         Symbol("u_w", "velocity of the wall along itself"),
         Symbol("k_p", "$k$ next to the wall"),
         Symbol("y_p", "distance from the wall of the centres of the cells next to it, half "
                "their width"),
         Symbol("y^*", "$y_p$ in the wall units of $u_*$"),
         Symbol(r"P_{k,p}, \varepsilon_p", "production of $k$, and $\\varepsilon$, in the cells "
                "next to the wall"),
         Symbol(r"y_{\mathrm{lam}}", "$y^*$ where the log law meets the viscous sublayer's "
                "$u^+ = y^+$"),
         Symbol(r"\varkappa", "von Kármán's constant", "KEpsilon:κ"),
         Symbol("E", "constant of the log law", "KEpsilon:E"),
         SYMBOL_C_MU),
        "Where $y^* \\leq y_{\\mathrm{lam}}$, 11.53 with the defaults $\\varkappa = 0.41$ and "
        "$E = 9.8$, the shear stress is the viscous one, $\\nu (u_p - u_w) / y_p$. The wall "
        "functions need the centres of the cells next to a wall in the log layer, from about "
        "$y^+ = 30$ out. `KEpsilon(wall_functions = true)`, the default, takes them, and "
        "`wall_shear_stress` gives $\\tau_w$ along a wall after a run.")


#: Where the east and north sides of each turbulent problem lie, which are the cavity's L_x
#: and L_y.
_FAR_SIDES = {"turbulent_channel": {"east": "L", "north": "2"},
              "heated_cavity": {"east": "1", "north": "H"},
              "turbulent_step": {"east": r"L_{\mathrm{u}} + L_{\mathrm{d}}", "north": "9"}}


def _turbulence_side_equation(o: Options, side: str) -> tuple[str, tuple[Symbol, ...]]:
    """The condition of the model's fields on one side, with the symbols it brings."""
    across, at, letter = _SIDE[side]
    fields = _fields(o)
    far = _FAR_SIDES.get(o.problem, {"east": "L_x", "north": "L_y"})
    at = far.get(side, at)
    along = _along(side)
    where = rf" \qquad \mathrm{{at}}\ {across} = {at}"
    condition = o.condition(side)

    def each(form) -> str:
        return r", \quad ".join(form(field) for field in fields)
    if condition == "periodic":
        ends = (("(x, 0, t)", f"(x, {far['north']}, t)") if across == "y" else
                ("(0, y, t)", f"({far['east']}, y, t)"))
        return each(lambda f: f"{f}{ends[0]} = {f}{ends[1]}"), ()
    if condition == "inflow" and o.problem == "turbulent_step":
        return (r"k = k_{\mathrm{in}}, \quad \varepsilon = \varepsilon_{\mathrm{in}}" + where,
                (SYMBOL_INFLOW_TURBULENCE,))
    if condition == "inflow":
        values = [rf"{f}_{{\mathrm{{{letter}}}}}" for f in fields]
        return (each(lambda f: rf"{f} = {f}_{{\mathrm{{{letter}}}}}({along}, t)") + where,
                (Symbol(", ".join(values), f"values of {_named_fields(o)} that the {side} "
                        "inflow brings", f"{_model_type(o)}:bcs"),))
    if o.resolving and condition in ("no_slip", "moving"):
        # The wall treatment sets ω next to the wall, which takes no condition on it
        return r", \quad ".join(f"{f} = 0" for f in fields if f != r"\omega") + where, ()
    return each(lambda f: rf"\frac{{\partial {f}}}{{\partial {across}}} = 0") + where, ()


def _turbulence_boundary_conditions(o: Options) -> Section:
    equations, symbols = [], []
    for side in SIDES:
        if o.condition(side) == "periodic" and side in ("north", "west"):
            continue
        equation, brought = _turbulence_side_equation(o, side)
        equations.append(equation)
        symbols += brought
    if o.problem == "turbulent_step":
        text = ("`TurbulentBackwardStep` gives $k$ and $\\varepsilon$ a condition on each side "
                "too: the inflow's values on the west side, `Dirichlet`, and no flux through the "
                "others, `Neumann`, unless its model has conditions of its own, "
                "`KEpsilon(bcs = (k = sides, ε = sides))`.")
    elif o.viscosity in K_OMEGA_MODELS:
        text = ("Each side takes a condition for $k$ and $\\omega$ too, by default the flow's: "
                "periodic where the flow is, and no flux through a free-slip wall or an "
                "outflow; on a no-slip wall $k = 0$, `Dirichlet(0.0)`, and the wall treatment "
                "sets $\\omega$ in the cells next to it"
                + (", [eq:Wall treatment]. " if _walls(o) else ". ") +
                f"`{_model_type(o)}(bcs = (k = sides, ω = sides))` gives conditions of one's "
                "own, each side's `Dirichlet`, `Neumann` or `Periodic`, as a scalar's; without "
                f"the wall treatment, `{_model_type(o)}(wall_treatment = false)`, a no-slip "
                "wall needs them.")
    elif o.viscosity == "spalart_allmaras":
        text = ("Each side takes a condition for $\\tilde{\\nu}$ too, by default zero on a "
                "no-slip wall, `Dirichlet(0.0)`, and elsewhere the flow's: periodic where the "
                "flow is, and no flux through a free-slip wall or an outflow. "
                "`SpalartAllmaras(bcs = (ν̃ = sides,))` gives conditions of one's own, each "
                "side's `Dirichlet`, `Neumann` or `Periodic`, as a scalar's.")
    elif o.low_re:
        text = ("Each side takes a condition for $k$ and $\\tilde{\\varepsilon}$ too, by "
                "default zero on a no-slip wall, `Dirichlet(0.0)`, and elsewhere the flow's: "
                "periodic where the flow is, and no flux through a free-slip wall or an "
                f"outflow. `{_model_type(o)}(bcs = (k = sides, ε = sides))` gives conditions of "
                "one's own, each side's `Dirichlet`, `Neumann` or `Periodic`, as a scalar's, "
                "`ε` being $\\tilde{\\varepsilon}$.")
    else:
        text = ("Each side takes a condition for $k$ and $\\varepsilon$ too, by default the "
                "flow's: periodic where the flow is, and no flux through a no-slip wall, a "
                "free-slip wall or an outflow. `KEpsilon(bcs = (k = sides, ε = sides))` gives "
                "conditions of one's own, each side's `Dirichlet`, `Neumann` or `Periodic`, as a "
                "scalar's.")
    if o.problem == "cavity" and any(o.condition(side) == "inflow" for side in SIDES):
        first = _fields(o)[0]
        value = "ν̃" if first == r"\tilde{\nu}" else first
        text += (f" An inflow needs the values of {_named_fields(o)} it brings, as in "
                 f"`Dirichlet((s, t) -> {value})`, $s$ being the coordinate along the side.")
        if o.resolving and _walls(o):
            wall = ("its `Dirichlet(0.0)` for $k$" if o.viscosity in K_OMEGA_MODELS
                    else "its `Dirichlet(0.0)`")
            text += (" Conditions of one's own replace all the default ones, so a no-slip wall "
                     f"then takes {wall} from them too.")
    walls = "At a no-slip wall, the block's sides among them," if o.blocks else "At a no-slip wall"
    if o.resolving:
        vanishing = "$\\tilde{\\nu}$" if o.viscosity == "spalart_allmaras" else "$k$"
        after = (f"Where {vanishing} vanishes on a no-slip wall, so does $\\nu_t$: the shear "
                 "stress on the wall is the viscous one, which `wall_shear_stress` gives along "
                 "it after a run." if _walls(o) else "")
    else:
        after = (f"{walls} the wall functions set $\\varepsilon$ in the cells next to it, "
                 "[eq:Wall functions], whatever its condition." if _walls(o) else "")
    return Section("Turbulence boundary conditions", text, tuple(equations), tuple(symbols),
                   after)


SYMBOL_RATE = Symbol(r"\Lambda", "largest rate of the explicit convection and diffusion over the "
                     "cells")


def _turbulence_stepping(o: Options) -> Section:
    """How MAC2 steps k and ε, after each step of the flow."""
    if o.low_re:
        return _low_re_stepping(o)
    if o.viscosity in K_OMEGA_MODELS:
        return _k_omega_stepping(o)
    if o.viscosity == "spalart_allmaras":
        return _spalart_allmaras_stepping(o)
    after = ("The turbulence lags the flow by a step and is first order in time: the model is "
             "for steady flows. A run to a steady state waits for $k$ and $\\varepsilon$ to "
             "settle too, until $U \\max |\\Delta k| / (\\Delta t \\max k)$, and the same of "
             "$\\varepsilon$, falls below `tol`.")
    if _walls(o):
        after = ("With wall functions the cells next to a no-slip wall then take the log law's "
                 "production and $\\varepsilon$, [eq:Wall functions], a cell next to two walls "
                 "the larger of each. " + after)
    return Section(
        "Stepping k and ε",
        "After each step of the flow, $k$ and $\\varepsilon$ take a step of their own with the "
        "new velocity, in $N_{\\mathrm{s}}$ equal substeps, as many as their convection and "
        "diffusion need to stay stable. Convection, by `KEpsilon(scheme = …)`, `VanLeer()` by "
        "default, diffusion and production are explicit, and destruction implicit at the rate "
        "$\\varepsilon / k$ of the substep's start, which keeps both positive.",
        (r"k' = \frac{k + \Delta t_{\mathrm{s}} \left(-\nabla \cdot (\mathbf{u}\, k) + D_k + "
         r"P_k\right)}{1 + \Delta t_{\mathrm{s}}\, \varepsilon / k}",
         r"\varepsilon' = \frac{\varepsilon + \Delta t_{\mathrm{s}} \left(-\nabla \cdot "
         r"(\mathbf{u}\, \varepsilon) + D_\varepsilon + C_1 \frac{\varepsilon}{k} P_k\right)}"
         r"{1 + \Delta t_{\mathrm{s}}\, C_2\, \varepsilon / k}",
         r"\Delta t_{\mathrm{s}} = \frac{\Delta t}{N_{\mathrm{s}}}, \quad "
         r"N_{\mathrm{s}} = \left\lceil \frac{\Delta t\, \Lambda}{0.4} \right\rceil",
         r"\Lambda = \max \left[\frac{|u|}{\Delta x} + \frac{|v|}{\Delta y} + 2 D "
         r"\left(\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2}\right)\right], \quad "
         r"D = \nu + \frac{\nu_t}{\min(\sigma_k, \sigma_\varepsilon)}"),
        (Symbol(r"k', \varepsilon'", "$k$ and $\\varepsilon$ after a substep"),
         Symbol(r"D_k, D_\varepsilon", "diffusion of $k$ and of $\\varepsilon$, as in their "
                "equations"),
         Symbol(r"\Delta t_{\mathrm{s}}", "length of a substep"),
         Symbol(r"N_{\mathrm{s}}", "number of substeps in a step of the flow"),
         SYMBOL_DT,
         SYMBOL_RATE,
         Symbol("D", "larger diffusivity of $k$ and $\\varepsilon$, $\\nu_t$ being the largest "
                "of the cell's and its four neighbours'"),
         SYMBOL_CONTROL_VOLUME),
        after)


def _low_re_stepping(o: Options) -> Section:
    """How MAC2 steps k and ε̃ of a low-Reynolds-number model, after each step of the flow:
    as the k-ε model's, but for the near-wall terms and the diffusion along y, implicit."""
    chien = o.viscosity == "chien"
    if chien:
        factors = (r"a_k = 1 + \Delta t_{\mathrm{s}} \left(\frac{\tilde{\varepsilon}}{k} + "
                   r"\frac{2 \nu}{d^2}\right), \quad a_\varepsilon = 1 + \Delta t_{\mathrm{s}} "
                   r"\left(C_2 f_2 \frac{\tilde{\varepsilon}}{k} + \frac{2 \nu}{d^2}\, "
                   r"e^{-y^+ / 2}\right)")
        source, brought = "", (SYMBOL_WALL_DISTANCE, SYMBOL_Y_PLUS)
    else:
        factors = (r"a_k = 1 + \Delta t_{\mathrm{s}}\, \frac{\tilde{\varepsilon} + 2 \nu "
                   r"|\nabla \sqrt{k}|^2}{k}, \quad a_\varepsilon = 1 + \Delta t_{\mathrm{s}}"
                   r"\, C_2 f_2 \frac{\tilde{\varepsilon}}{k}")
        source = r" + 2 \nu \nu_t \vert \nabla \nabla \mathbf{u} \vert^2"
        brought = (SYMBOL_HESSIAN,)
    return Section(
        "Stepping k and ε",
        "After each step of the flow, $k$ and $\\tilde{\\varepsilon}$ take a step of their own "
        "with the new velocity, in $N_{\\mathrm{s}}$ equal substeps. Convection, by "
        f"`{_model_type(o)}(scheme = …)`, `VanLeer()` by default, diffusion along $x$ and "
        "production are explicit"
        + ("" if chien else ", and so is the source of $\\tilde{\\varepsilon}$")
        + "; destruction is implicit, at the rates of the substep's start, which keeps both "
        "positive, and so is diffusion along $y$, which cells clustered at the walls would "
        "otherwise hold to substeps of order $\\Delta y^2 / \\nu$: a tridiagonal system along "
        "each column of cells.",
        (r"a_k k' - \Delta t_{\mathrm{s}}\, \partial_y (\Gamma_k\, \partial_y k') = k + "
         r"\Delta t_{\mathrm{s}} R_k",
         r"a_\varepsilon \tilde{\varepsilon}' - \Delta t_{\mathrm{s}}\, \partial_y "
         r"(\Gamma_\varepsilon\, \partial_y \tilde{\varepsilon}') = \tilde{\varepsilon} + "
         r"\Delta t_{\mathrm{s}} R_\varepsilon",
         r"R_k = -\nabla \cdot (\mathbf{u}\, k) + \partial_x (\Gamma_k\, \partial_x k) + P_k",
         r"R_\varepsilon = -\nabla \cdot (\mathbf{u}\, \tilde{\varepsilon}) + \partial_x "
         r"(\Gamma_\varepsilon\, \partial_x \tilde{\varepsilon}) + C_1 "
         r"\frac{\tilde{\varepsilon}}{k} P_k" + source,
         factors,
         r"\Gamma_k = \nu + \frac{\nu_t}{\sigma_k}, \quad \Gamma_\varepsilon = \nu + "
         r"\frac{\nu_t}{\sigma_\varepsilon}",
         r"\Delta t_{\mathrm{s}} = \frac{\Delta t}{N_{\mathrm{s}}}, \quad "
         r"N_{\mathrm{s}} = \left\lceil \frac{\Delta t\, \Lambda}{0.4} \right\rceil",
         r"\Lambda = \max \left[\frac{|u|}{\Delta x} + \frac{|v|}{\Delta y} + "
         r"\frac{2 \Gamma}{\Delta x^2}\right], \quad \Gamma = \nu + "
         r"\frac{\nu_t}{\min(\sigma_k, \sigma_\varepsilon)}"),
        (Symbol(r"k', \tilde{\varepsilon}'", "$k$ and $\\tilde{\\varepsilon}$ after a substep"),
         Symbol(r"\partial_x, \partial_y", "derivatives along $x$ and along $y$"),
         Symbol(r"\Gamma_k, \Gamma_\varepsilon", "diffusivities of $k$ and of "
                "$\\tilde{\\varepsilon}$"),
         Symbol(r"R_k, R_\varepsilon", "explicit rates of change of $k$ and of "
                "$\\tilde{\\varepsilon}$"),
         Symbol(r"a_k, a_\varepsilon", "factors of the implicit destruction of $k$ and of "
                "$\\tilde{\\varepsilon}$"),
         *brought,
         Symbol(r"\Delta t_{\mathrm{s}}", "length of a substep"),
         Symbol(r"N_{\mathrm{s}}", "number of substeps in a step of the flow"),
         SYMBOL_DT,
         SYMBOL_RATE,
         Symbol(r"\Gamma", "diffusivity in $\\Lambda$, the largest of the model's diffusivities "
                "over the cell and its two neighbours along $x$"),
         SYMBOL_CONTROL_VOLUME),
        "The turbulence lags the flow by a step and is first order in time: the model is for "
        "steady flows. A run to a steady state waits for $k$ and $\\tilde{\\varepsilon}$ to "
        "settle too, until $U \\max |\\Delta k| / (\\Delta t \\max k)$, and the same of "
        "$\\tilde{\\varepsilon}$, falls below `tol`."
        + (" In a laminar flow, as the cavity's is at `LidDrivenCavity()`'s "
           "$\\mathrm{Re} = 100$ without an inflow, $k$ and $\\tilde{\\varepsilon}$ decay away "
           "at a steady rate, which keeps this up until they underflow, near $t = 400$: a run "
           "there goes up to a time `tend`."
           if o.decaying else ""))


def _settling(o: Options) -> str:
    """What a run of a model that resolves the viscous sublayer waits for, and how its
    turbulence decays in the cavity's laminar flow."""
    fields = _named_fields(o)
    measure = " and the same of ".join(
        f"$U \\max |\\Delta {f}| / (\\Delta t \\max {f})$" if i == 0 else f"${f}$"
        for i, f in enumerate(_fields(o)))
    return ("The turbulence lags the flow by a step and is first order in time: the model is "
            f"for steady flows. A run to a steady state waits for {fields} to settle too, until "
            f"{measure} falls below `tol`."
            + (f" In a laminar flow, as the cavity's is at `LidDrivenCavity()`'s "
               f"$\\mathrm{{Re}} = 100$ without an inflow, {fields} decay away at a steady rate, "
               "which keeps this up until they underflow: a run there goes up to a time `tend`."
               if o.decaying else ""))


_SUBSTEPS = (r"\Delta t_{\mathrm{s}} = \frac{\Delta t}{N_{\mathrm{s}}}, \quad "
             r"N_{\mathrm{s}} = \left\lceil \frac{\Delta t\, \Lambda}{0.4} \right\rceil")


def _k_omega_stepping(o: Options) -> Section:
    """How MAC2 steps a k-ω model's k and ω, after each step of the flow."""
    t = _model_type(o)
    if o.viscosity == "k_omega":
        diffusivities = (r"\Gamma_k = \nu + \sigma_k \frac{k}{\omega}, \quad \Gamma_\omega = "
                         r"\nu + \sigma_\omega \frac{k}{\omega}")
        production = (r"P_\omega = \gamma \frac{\omega}{\hat{\omega}} \dot{\gamma}^2, \quad "
                      r"C = \frac{\sigma_d}{\omega} \nabla k \cdot \nabla \omega")
    else:
        diffusivities = (r"\Gamma_k = \nu + \sigma_k \nu_t, \quad \Gamma_\omega = \nu + "
                         r"\sigma_\omega \nu_t")
        production = (r"P_\omega = \gamma \dot{\gamma}^2, \quad C = 2 (1 - F_1) "
                      r"\frac{\sigma_{\omega 2}}{\omega} \nabla k \cdot \nabla \omega")
    beta = r"\beta_0" if o.viscosity == "k_omega" else r"\beta"
    return Section(
        "Stepping k and ω",
        "After each step of the flow, $k$ and $\\omega$ take a step of their own with the new "
        "velocity, in $N_{\\mathrm{s}}$ equal substeps, each taking $\\nu_t$, the diffusivities"
        + (" and $F_1$" if o.viscosity == "sst" else "") + " from its start. Convection, by "
        f"`{t}(scheme = …)`, `VanLeer()` by default, diffusion along $x$, production and the "
        "positive part $C^+$ of the cross-diffusion are explicit; destruction is implicit, and "
        "with it the negative part $C^-$, a rate of destruction, which keeps both positive; and "
        "so is diffusion along $y$, which cells clustered at the walls would otherwise hold to "
        "substeps of order $\\Delta y^2 / \\nu$: a tridiagonal system along each column of "
        "cells. $\\nabla k \\cdot \\nabla \\omega$ comes from central differences."
        + (" With the wall treatment the cells next to a no-slip wall keep $\\omega_p$, "
           "[eq:Wall treatment], which their rows of the systems impose." if _walls(o) else ""),
        (r"a_k k' - \Delta t_{\mathrm{s}}\, \partial_y (\Gamma_k\, \partial_y k') = k + "
         r"\Delta t_{\mathrm{s}} R_k",
         r"a_\omega \omega' - \Delta t_{\mathrm{s}}\, \partial_y (\Gamma_\omega\, \partial_y "
         r"\omega') = \omega + \Delta t_{\mathrm{s}} R_\omega",
         r"R_k = -\nabla \cdot (\mathbf{u}\, k) + \partial_x (\Gamma_k\, \partial_x k) + P_k",
         r"R_\omega = -\nabla \cdot (\mathbf{u}\, \omega) + \partial_x (\Gamma_\omega\, "
         r"\partial_x \omega) + P_\omega + C^+",
         r"a_k = 1 + \Delta t_{\mathrm{s}} \beta^* \omega, \quad a_\omega = 1 + \Delta "
         rf"t_{{\mathrm{{s}}}} \left({beta} \omega + \frac{{C^-}}{{\omega}}\right), \quad "
         r"C = C^+ - C^-",
         production, diffusivities, _SUBSTEPS,
         r"\Lambda = \max \left[\frac{|u|}{\Delta x} + \frac{|v|}{\Delta y} + "
         r"\frac{2 \Gamma}{\Delta x^2}\right], \quad \Gamma = \max(\Gamma_k, \Gamma_\omega)"),
        (Symbol(r"k', \omega'", "$k$ and $\\omega$ after a substep"),
         Symbol(r"\partial_x, \partial_y", "derivatives along $x$ and along $y$"),
         Symbol(r"\Gamma_k, \Gamma_\omega", "diffusivities of $k$ and of $\\omega$"),
         Symbol(r"R_k, R_\omega", "explicit rates of change of $k$ and of $\\omega$"),
         Symbol(r"a_k, a_\omega", "factors of the implicit destruction of $k$ and of "
                "$\\omega$"),
         Symbol(r"P_\omega", "production of $\\omega$"),
         Symbol("C, C^+, C^-", "cross-diffusion, and its positive and negative parts"),
         # SST's β, blended by F_1, is set out with the model
         *([Symbol(r"\beta_0", "constant of the destruction of $\\omega$", f"{t}:β0")]
           if o.viscosity == "k_omega" else []),
         Symbol(r"\Delta t_{\mathrm{s}}", "length of a substep"),
         Symbol(r"N_{\mathrm{s}}", "number of substeps in a step of the flow"),
         SYMBOL_DT, SYMBOL_RATE,
         Symbol(r"\Gamma", "diffusivity in $\\Lambda$, the largest of the model's diffusivities "
                "over the cell and its two neighbours along $x$"),
         SYMBOL_CONTROL_VOLUME),
        _settling(o))


def _spalart_allmaras_stepping(o: Options) -> Section:
    """How MAC2 steps Spalart–Allmaras's ν̃, after each step of the flow."""
    return Section(
        "Stepping ν̃",
        "After each step of the flow, $\\tilde{\\nu}$ takes a step of its own with the new "
        "velocity, in $N_{\\mathrm{s}}$ equal substeps, each taking $\\nu_t$, the diffusivity "
        "and the model's terms from its start. Convection, by `SpalartAllmaras(scheme = …)`, "
        "`VanLeer()` by default, diffusion along $x$ and the model's terms are explicit, but "
        "for the rate $A$, which is implicit: the larger of the rates that destroy "
        "$\\tilde{\\nu}$, which keeps it positive, and of the slope of the model's terms, which "
        "keeps it from flipping between two values every step near the walls, where the "
        "destruction grows as a high power of $\\tilde{\\nu}$. Diffusion along $y$ is implicit "
        "too, which cells clustered at the walls would otherwise hold to substeps of order "
        "$\\Delta y^2 / \\nu$: a tridiagonal system along each column of cells.",
        (r"a\, \tilde{\nu}' - \Delta t_{\mathrm{s}}\, \partial_y (\Gamma_{\tilde{\nu}}\, "
         r"\partial_y \tilde{\nu}') = \tilde{\nu} + \Delta t_{\mathrm{s}} R, \quad a = 1 + "
         r"\Delta t_{\mathrm{s}} A",
         r"R = -\nabla \cdot (\mathbf{u}\, \tilde{\nu}) + \partial_x (\Gamma_{\tilde{\nu}}\, "
         r"\partial_x \tilde{\nu}) + \frac{c_{b2}}{\sigma_{\tilde{\nu}}} |\nabla \tilde{\nu}|^2 "
         r"+ (P - E + A) \tilde{\nu}, \quad \Gamma_{\tilde{\nu}} = \frac{\nu + \tilde{\nu}}"
         r"{\sigma_{\tilde{\nu}}}",
         r"P = c_{b1} (1 - f_{t2}) \tilde{S}, \quad E = \left(c_{w1} f_w - \frac{c_{b1}}"
         r"{\varkappa^2} f_{t2}\right) \frac{\tilde{\nu}}{d^2}",
         r"A = \max\left(P^- + E^+, -\frac{\mathrm{d} Q}{\mathrm{d} \tilde{\nu}}\right), \quad "
         r"Q = (P - E)\, \tilde{\nu}",
         _SUBSTEPS,
         r"\Lambda = \max \left[\frac{|u|}{\Delta x} + \frac{|v|}{\Delta y} + "
         r"\frac{2 \Gamma}{\Delta x^2}\right]"),
        (Symbol(r"\tilde{\nu}'", "$\\tilde{\\nu}$ after a substep"),
         Symbol(r"\partial_x, \partial_y", "derivatives along $x$ and along $y$"),
         Symbol(r"\Gamma_{\tilde{\nu}}", "diffusivity of $\\tilde{\\nu}$"),
         Symbol(r"\Gamma", "diffusivity in $\\Lambda$, the largest of the model's diffusivities "
                "over the cell and its two neighbours along $x$"),
         Symbol("R", "explicit rate of change of $\\tilde{\\nu}$"),
         Symbol("a", "factor of the implicit rate"),
         Symbol("P, E", "rates of the production and of the destruction of $\\tilde{\\nu}$"),
         Symbol("P^-, E^+", "negative part of $P$, where $f_{t2}$ exceeds 1, and positive part "
                "of $E$"),
         Symbol("A", "implicit rate"),
         Symbol("Q", "the model's terms but its transport"),
         Symbol(r"\Delta t_{\mathrm{s}}", "length of a substep"),
         Symbol(r"N_{\mathrm{s}}", "number of substeps in a step of the flow"),
         SYMBOL_DT, SYMBOL_RATE, SYMBOL_CONTROL_VOLUME),
        _settling(o))


#: The map of each clustering, for the direction x or y: toward both sides, toward the low
#: side and toward the high side.
_CLUSTERED = {
    "both": r"s_{d}(\xi) = \frac{1}{2} \left(1 + \frac{\tanh(\beta_{d} (2 \xi - 1))}"
            r"{\tanh \beta_{d}}\right)",
    "low": r"s_{d}(\xi) = 1 + \frac{\tanh(\beta_{d} (\xi - 1))}{\tanh \beta_{d}}",
    "high": r"s_{d}(\xi) = \frac{\tanh(\beta_{d} \xi)}{\tanh \beta_{d}}",
}
_ENDS = {"x": ("west", "east"), "y": ("south", "north")}


def _length(o: Options, d: str) -> tuple[str, list[Symbol]]:
    """The length of the rectangle along the direction d as a factor of the equations, empty
    where it is the unit of length, with its symbols."""
    if o.problem == "cavity":
        return f"L_{d}\\, ", [Symbol(f"L_{d}", "width of the rectangle" if d == "x" else
                                    "height of the rectangle", f"LidDrivenCavity:L{d}")]
    if o.problem == "step" and d == "x":
        # The step's inlet channel takes uniform cells only, without this section
        return "L\\, ", [SYMBOL_STEP_L]
    if o.problem == "heated_cavity" and d == "y":
        return "H\\, ", [SYMBOL_HEIGHT]
    if o.problem == "rayleigh_benard" and d == "x":
        return "L\\, ", [SYMBOL_LAYER]
    if o.problem == "turbulent_channel":
        return ("L\\, ", [SYMBOL_CHANNEL_L]) if d == "x" else ("2\\, ", [])
    if o.problem == "turbulent_step":
        # The block takes uniform cells only, without this section
        return ((r"(L_{\mathrm{u}} + L_{\mathrm{d}})\, ", [SYMBOL_UPSTREAM, SYMBOL_DOWNSTREAM])
                if d == "x" else ("9\\, ", []))
    return "", []


def _grid_direction(o: Options, d: str) -> tuple[list[str], list[Symbol], str]:
    """The equations, symbols and Julia spacing of the faces along the direction d."""
    spacing = getattr(o, f"{d}_spacing")
    low, high = _ENDS[d]
    length, lengths = _length(o, d)
    faces = [Symbol(f"{d}_i", f"positions of the cell faces along ${d}$",
                    "IncompressibleCFD.cell_faces"),
             Symbol(f"N_{d}", f"number of cells along ${d}$, even", f"MAC2.N{d}"), *lengths]
    count = rf"\quad i = 1, \ldots, N_{d} + 1"
    if spacing == "uniform":
        return ([rf"{d}_i = {length}\frac{{i - 1}}{{N_{d}}}, {count}"], faces, "UniformSpacing()")
    equations = [rf"{d}_i = {length}s_{d}\left(\frac{{i - 1}}{{N_{d}}}\right), {count}"]
    symbols = faces + [Symbol(rf"s_{d}(\xi)", f"map that lays out the faces along ${d}$, "
                              "increasing from $s(0) = 0$ to $s(1) = 1$", f"MAC2:{d}")]
    if spacing == "mapped":
        return equations, symbols, "MappedSpacing(s)"
    side = "both" if spacing == "both" else "low" if spacing == low else "high"
    equations.append(_CLUSTERED[side].replace("{d}", d))
    symbols.append(Symbol(rf"\beta_{d}", f"strength of the clustering along ${d}$; each unit "
                          "shrinks the cells next to a side about $e^2$-fold",
                          "ClusteredSpacing.β"))
    toward = "" if spacing == "both" else f"; toward = :{spacing}"
    return equations, symbols, f"ClusteredSpacing(β{toward})"


def _grid(o: Options) -> Section:
    equations, symbols, spacings = [], [Symbol(r"\xi", "position along a direction as a "
                                               "fraction of its cells")], {}
    for d in ("x", "y"):
        found, found_symbols, spacings[d] = _grid_direction(o, d)
        equations += found
        symbols += [symbol for symbol in found_symbols if symbol not in symbols]
    after = ("Second order needs a smooth map. The default time step follows the narrowest "
             "cells, and the solves along a stretched direction are dense. With "
             "`psolver = :cg` the cells must be uniform, and `MAC4` and the DGSEM have "
             "uniform cells only.")
    one_sided = [d for d in ("x", "y") if getattr(o, f"{d}_spacing") in _ENDS[d]
                 and o.condition(_ENDS[d][1]) == "periodic"]
    if one_sided:
        after += (" Across periodic sides the cells at the two ends should match, as they do "
                  "toward both sides: where the widths jump along "
                  + " and ".join(f"${d}$" for d in one_sided) + ", the TVD limiters clip.")
    # xi appears only in the map of a clustering
    if not any(r"\xi" in equation for equation in equations):
        symbols = symbols[1:]
    return Section(
        "Grid",
        "The equations hold at every point; `MAC2(Nx, Ny; x = …, y = …)` solves them on "
        f"$N_x \\times N_y$ cells, laid out along $x$ by `{spacings['x']}` and along $y$ by "
        f"`{spacings['y']}`, to resolve thin layers with fewer cells. The faces of the cells "
        "lie at",
        tuple(equations), tuple(symbols), after)


def unsupported(options: Options) -> list[str]:
    """Why the discretization of a setup cannot take it, or nothing where it can: what
    simulate refuses, and the stretched cells that MAC2 alone has."""
    o = normalise(options)
    name = {"mac2": "MAC2", "mac4": "MAC4", "dgsem": "The DGSEM"}[o.discretization]
    reasons = []
    if o.discretization == "mac4":
        if not o.cavity_walls:
            reasons.append(f"{name} imposes the cavity's walls only.")
        if o.scalar or o.temperature:
            reasons.append(f"{name} carries no scalar.")
    if o.discretization != "mac2":
        if o.blocks:
            reasons.append(f"{name} takes no solid blocks, which MAC2 alone takes.")
        if o.turbulent:
            reasons.append(f"{name} takes no turbulence model, which MAC2 alone takes.")
        elif o.viscosity != "constant":
            reasons.append(f"{name} refuses a variable viscosity.")
        if o.phase:
            reasons.append(f"{name} carries no phase field, which MAC2 alone carries.")
        if o.vof:
            reasons.append(f"{name} tracks no volume fraction, which MAC2 alone tracks.")
        if o.level_set:
            reasons.append(f"{name} carries no level set, which MAC2 alone carries.")
        if o.density != "constant":
            reasons.append(f"{name} refuses a variable density.")
        if o.convection != "central":
            reasons.append("MAC4 convects by central differences only."
                           if o.discretization == "mac4"
                           else f"{name} convects with an upwind flux, not a scheme of MAC2's.")
        if (o.x_spacing, o.y_spacing) != ("uniform", "uniform"):
            reasons.append(f"{name} has uniform cells only." if o.discretization == "mac4"
                           else f"{name} has uniform elements only.")
    return reasons


#: Where the staggered grid holds its unknowns: the pressure at the centres of the cells,
#: each velocity component at the middle of the faces normal to it.
_STAGGERED = (r"p_{i,j} \approx p(x_{i-1/2}, y_{j-1/2}), \quad "
              r"u_{i,j} \approx u(x_i, y_{j-1/2}), \quad v_{i,j} \approx v(x_{i-1/2}, y_j)")
SYMBOL_H = Symbol("h", "width of the cells, or of the elements")
SYMBOL_FACES = (Symbol("x_i", "positions of the cell faces along $x$",
                       "IncompressibleCFD.cell_faces"),
                Symbol("y_i", "positions of the cell faces along $y$",
                       "IncompressibleCFD.cell_faces"))
SYMBOL_CELLS = (Symbol("N_x", "number of cells along $x$, even", "MAC2.Nx"),
                Symbol("N_y", "number of cells along $y$, even", "MAC2.Ny"))
SYMBOL_CONTROL_VOLUME = Symbol(r"\Delta x, \Delta y", "widths of the control volume")
SYMBOL_DT = Symbol(r"\Delta t", "time step: the time scheme's default, unless `dt` gives it",
                   "simulate:dt")


def _discretization(o: Options) -> Section:
    reasons = unsupported(o)
    beyond = (" This setup is beyond it: " + " ".join(reasons)) if reasons else ""
    if o.discretization == "dgsem":
        return Section(
            "Discretization",
            "`DGSEM(Kx, Ky, p)` covers the rectangle with $K_x \\times K_y$ elements: in each, "
            "the velocity is a polynomial of degree $q$ in each direction, held at the "
            "Legendre–Gauss–Lobatto nodes, and the pressure one degree lower, at Gauss nodes. "
            "Convection is skew-symmetric with a local Lax–Friedrichs flux, the viscous term "
            "takes interior penalties, every boundary condition is imposed weakly, and the "
            "projection leaves the velocity divergence-free to rounding. Fast "
            "diagonalization inverts the pressure and viscous systems." + beyond,
            (r"\mathbf{u}_h \vert_{\Omega_e} \in Q_q(\Omega_e)^2, \quad "
             r"p_h \vert_{\Omega_e} \in Q_{q-1}(\Omega_e)",
             r"\Vert \mathbf{u}_h - \mathbf{u} \Vert = O(h^{q+1}), \quad "
             r"\Vert p_h - p \Vert \approx O(h^q)"),
            (Symbol(r"\mathbf{u}_h, p_h", "discrete velocity and pressure"),
             Symbol(r"\Omega_e", "an element"),
             Symbol("K_x", "number of elements along $x$", "DGSEM.Kx"),
             Symbol("K_y", "number of elements along $y$", "DGSEM.Ky"),
             Symbol("q", "degree of the velocity's polynomials", "DGSEM.p"),
             Symbol(r"Q_q(\Omega_e)", "polynomials of degree $q$ in each direction on "
                    "$\\Omega_e$"),
             SYMBOL_H),
            "The DGSEM takes every side and scalars with their buoyancy, on any rectangle; "
            "it refuses a variable viscosity or density, and its elements are uniform.",
        )
    order = 4 if o.discretization == "mac4" else 2
    if o.discretization == "mac4":
        text = ("`MAC4(N)` lays the staggered grid on $N \\times N$ cells of the unit square: "
                "fourth-order differences and interpolations inside, one-sided closures at "
                "the walls that need no pressure boundary condition, and fast "
                "diagonalization for the pressure and viscous systems, which are not "
                "symmetric.")
        after = ("MAC4 takes the cavity's walls only, on the unit square and uniform cells, "
                 "and neither scalars nor models of the fluid.")
        cells = (Symbol("N", "number of cells along each side of the unit square, 8 or more"),)
    else:
        text = ("`MAC2(Nx, Ny)` holds the pressure at the centres of $N_x \\times N_y$ cells "
                "and each velocity component at the middle of the faces normal to it, the "
                "staggered layout that keeps the pressure and the velocity coupled. "
                "Second-order differences and interpolations make its operators, and fast "
                "transforms matched to the sides solve for the pressure.")
        after = ("The pressure converges at second order too, but at first order within a few "
                 "cells of a corner where an inflow meets another side. "
                 "MAC2 takes every side, scalars with their buoyancy, a variable viscosity "
                 "and density, turbulence models and stretched cells. With `psolver = :cg` "
                 "conjugate gradients solve for the pressure instead, between walls and "
                 "inflows only.")
        cells = SYMBOL_CELLS
    return Section(
        "Discretization", text + beyond,
        (_STAGGERED,
         rf"\Vert \mathbf{{u}}_h - \mathbf{{u}} \Vert = O(h^{order})"),
        (Symbol(r"p_{i,j}, u_{i,j}, v_{i,j}", "the unknowns of the staggered grid"),
         *SYMBOL_FACES, *cells,
         Symbol(r"\mathbf{u}_h, p_h", "discrete velocity and pressure"), SYMBOL_H),
        after,
    )


#: Each TVD limiter of the upwind ratio r: no new extrema for r ≤ 0, central for r = 1.
LIMITERS = {
    "van_leer": r"\psi(r) = \frac{r + |r|}{1 + |r|}",
    "koren": r"\psi(r) = \max\left(0, \min\left(2r, \frac{1 + 2r}{3}, 2\right)\right)",
    "minmod": r"\psi(r) = \max\left(0, \min(1, r)\right)",
    "superbee": r"\psi(r) = \max\left(0, \min(2r, 1), \min(r, 2)\right)",
    "mc": r"\psi(r) = \max\left(0, \min\left(2r, \frac{1 + r}{2}, 2\right)\right)",
}
_LIMITER_NAMES = {"van_leer": "`VanLeer()`", "koren": "`Koren()`", "minmod": "`Minmod()`",
                  "superbee": "`Superbee()`", "mc": "`MC()`"}


def _convection(o: Options) -> Section:
    flux = (r"\nabla \cdot (\mathbf{u}\, \theta) \approx \frac{J_e - J_w}{\Delta x} + "
            r"\frac{J_n - J_s}{\Delta y}, \quad J_f = \bar{u}_f\, \hat{\theta}_f")
    symbols = [
        Symbol(r"\theta", "convected quantity: $u$ or $v$ on its control volume, or a "
               "scalar on its cell"),
        SYMBOL_CONTROL_VOLUME,
        Symbol("J_e, J_w, J_n, J_s", "fluxes through its east, west, north and south sides"),
        Symbol(r"\bar{u}_f", "velocity normal to side $f$, the mean of the faces either side"),
        Symbol(r"\hat{\theta}_f", r"value of $\theta$ on side $f$, from the convection scheme",
               "MAC2:scheme"),
    ]
    scheme = o.convection
    if scheme in ("central", "blend"):
        sides = Symbol(r"\theta_L, \theta_R", "values either side of side $f$, $L$ on the "
                       "side of lower $x$ or $y$")
        if scheme == "central":
            equations = (flux, r"\hat{\theta}_f = \frac{\theta_L + \theta_R}{2}")
            symbols.append(sides)
            text = ("`Central()` takes the mean of the values either side of each face: "
                    "second order, and it conserves the kinetic energy, on stretched cells "
                    "too. Where the cell Reynolds number $|u| h / \\nu$ passes about 2 it "
                    "oscillates.")
        else:
            equations = (flux, r"\hat{\theta}_f = \frac{\theta_L + \theta_R}{2} - "
                               r"\frac{\gamma}{2}\, \mathrm{sign}(\bar{u}_f) "
                               r"(\theta_R - \theta_L)")
            symbols += [sides, Symbol(r"\gamma", "weight of the upwind differences, from 0, "
                                      "central, to 1, first-order upwind", "Blend.γ")]
            text = ("`Blend(γ)` mixes central and upwind differences (Hirt's blend): "
                    "first order for any $\\gamma > 0$, and bounded at $\\gamma = 1$.")
    else:
        equations = (flux, r"\hat{\theta}_f = \theta_U + \frac{1}{2}\, \psi(r)\, "
                           r"(\theta_D - \theta_U), \quad r = \frac{\theta_U - \theta_{UU}}"
                           r"{\theta_D - \theta_U}", LIMITERS[scheme])
        symbols += [
            Symbol(r"\theta_U, \theta_D, \theta_{UU}", "values upwind and downwind of side "
                   "$f$, and one further upwind"),
            Symbol("r", "ratio of the upwind difference to the local one"),
            Symbol(r"\psi(r)", "limiter of the slope", "IncompressibleCFD.limiter"),
        ]
        text = (f"{_LIMITER_NAMES[scheme]} limits the slope of a second-order upwind "
                "value: second order where the solution is smooth, and bounded "
                "(total-variation diminishing) across sharp layers, so the flow stays "
                "free of oscillations at high cell Reynolds numbers $|u| h / \\nu$.")
    after = ("Each velocity component is convected in flux form on its own control volume, "
             "which spans halves of the cells either side of its face.")
    if scheme not in ("central", "blend"):
        after += (" Where the further upwind value lies beyond a wall or an inflow, the "
                  "face takes the upwind value $\\theta_U$; where the two nearest are "
                  "equal, too.")
    if o.scalar:
        after += (" The scalar is convected by the same scheme, which "
                  "`MAC2(...; scalar_scheme)` can change.")
    if o.phase:
        after += (" The phase field is convected by the same scheme, which "
                  "`MAC2(...; scalar_scheme)` can change: the package's example of the "
                  "Rayleigh–Taylor instability convects it with `VanLeer()`, which keeps it "
                  "within 1.06 as the interface rolls up.")
    if o.vof:
        after += (" The volume fraction is not convected by the scheme: MAC2 moves it "
                  "geometrically, [eq:Tracking the volume fraction]."
                  + (" The package's example of the dam break convects the velocity with "
                     "`VanLeer()`." if o.problem == "dam_break" else ""))
    if o.level_set:
        after += (" The level set is not convected by the scheme: MAC2 carries it with van "
                  "Leer fluxes of its own, [eq:Tracking the level set]."
                  + (" The package's example of the dam break convects the velocity with "
                     "`VanLeer()`." if o.problem == "dam_break" else ""))
    if o.problem == "turbulent_step" and scheme == "central":
        after += (" Behind the turbulent step central differences leave wiggles in the "
                  "channel's core that never settle: the package's example convects the "
                  "velocity with `VanLeer()`.")
    return Section("Convection", text, equations, tuple(symbols), after)


#: The predictor of each time scheme, from the velocity and pressure before the (sub)step.
_PREDICTOR = {
    "euler": r"\mathbf{u}^* = \mathbf{u}^n + \Delta t \left(\mathbf{F}^n - \nabla p^n\right)",
    "ab2": r"\mathbf{u}^* = \mathbf{u}^n + \Delta t \left(\frac{3}{2} \mathbf{F}^n - "
           r"\frac{1}{2} \mathbf{F}^{n-1} - \nabla p^n\right)",
    "rk3": r"\mathbf{u}^* = \mathbf{u}^{k-1} + \Delta t \left(\gamma_k \mathbf{F}^{k-1} + "
           r"\rho_k \mathbf{F}^{k-2} - 2 \alpha_k \nabla p^{k-1}\right)",
    "rk3cn": r"\mathbf{u}^* - \alpha_k \Delta t\, \nu \nabla^2 \mathbf{u}^* = \mathbf{u}^{k-1} + "
             r"\alpha_k \Delta t\, \nu \nabla^2 \mathbf{u}^{k-1} + \Delta t \left(\gamma_k "
             r"\mathbf{N}^{k-1} + \rho_k \mathbf{N}^{k-2} - 2 \alpha_k \nabla p^{k-1}\right)",
}
#: The default step of each time scheme on MAC2.
_DEFAULT_STEP = {
    "euler": r"\Delta t = \frac{1}{2} \min\left(\frac{h_c}{U}, \frac{h_\nu^2}{4 \nu}, "
             r"\frac{2 \nu}{U^2}\right)",
    "ab2": r"\Delta t = \frac{1}{2} \min\left(\frac{h_c}{U}, \frac{h_\nu^2}{8 \nu}, "
           r"\frac{\nu}{U^2}\right)",
    "rk3": r"\Delta t = \sigma \min\left(\frac{\sqrt{3}\, h_c}{2 U}, "
           r"\frac{2.51\, h_\nu^2}{8 \nu}\right)",
    "rk3cn": r"\Delta t = \sigma\, \frac{\sqrt{3}\, h_c}{2 U}",
}
_SCHEME_TEXT = {
    "euler": "`Euler()` steps forward, at first order in time.",
    "ab2": "`AB2()` is the second-order Adams–Bashforth scheme, whose first step is Euler's; "
           "it is `simulate`'s default.",
    "rk3": "`RK3()` is Wray's low-storage third-order Runge–Kutta scheme (Spalart, Moser & "
           "Rogers 1991), in three substeps as Le & Moin (1991) write it.",
    "rk3cn": "`RK3CN()` takes RK3's three substeps for the explicit terms and Crank–Nicolson's "
             "for the viscous term, which a direct solve inverts: fast transforms on MAC2, fast "
             "diagonalization on MAC4 and the DGSEM. It ignores the viscous limit on the step.",
}
_SAFETY = {"rk3": ("0.7", "0.4"), "rk3cn": ("1.5", "0.8")}


def _time_stepping(o: Options) -> Section:
    scheme = o.time_scheme
    runge_kutta = scheme in ("rk3", "rk3cn")
    if runge_kutta:
        step, before, after_step = r"2 \alpha_k \Delta t", "k-1", "k"
    else:
        step, before, after_step = r"\Delta t", "n", "n+1"
    correction = r" - \frac{\nu}{2} \nabla \cdot \mathbf{u}^*" if scheme == "rk3cn" else ""
    equations = [
        _PREDICTOR[scheme],
        rf"\nabla^2 \phi = \frac{{\nabla \cdot \mathbf{{u}}^*}}{{{step}}}, \quad "
        rf"\mathbf{{u}}^{{{after_step}}} = \mathbf{{u}}^* - {step}\, \nabla \phi, \quad "
        rf"p^{{{after_step}}} = p^{{{before}}} + \phi{correction}",
    ]
    symbols = [
        SYMBOL_DT,
        Symbol(r"\mathbf{u}^n, p^n", "velocity and pressure after $n$ steps"),
        Symbol(r"\mathbf{u}^*", "predicted velocity, not yet divergence-free"),
        Symbol(r"\phi", "pressure increment of the projection"),
    ]
    if scheme == "rk3cn":
        symbols.append(Symbol(r"\mathbf{N}", "explicit terms of RK3CN: convection, and the "
                              "buoyancy or a body force"))
    else:
        symbols.append(Symbol(r"\mathbf{F}", "explicit terms: convection, the viscous term, "
                              "and the buoyancy or a body force"))
    if runge_kutta:
        equations.append(r"(\gamma_k, \rho_k) = \left(\frac{8}{15}, 0\right), "
                         r"\left(\frac{5}{12}, -\frac{17}{60}\right), "
                         r"\left(\frac{3}{4}, -\frac{5}{12}\right), \quad "
                         r"\alpha_k = \frac{\gamma_k + \rho_k}{2}")
        symbols.append(Symbol(r"\gamma_k, \rho_k, \alpha_k", "coefficients of the $k$-th of "
                              "RK3's three substeps, from $\\mathbf{u}^0 = \\mathbf{u}^n$ to "
                              "$\\mathbf{u}^3 = \\mathbf{u}^{n+1}$"))
    equations.append(_DEFAULT_STEP[scheme])
    symbols += [SYMBOL_VELOCITY_SCALE,
                Symbol(r"h_c, h_\nu", "lengths of the cells that limit convection and "
                       "diffusion: $2/h_c = 1/\\Delta x + 1/\\Delta y$ and "
                       "$2/h_\\nu^2 = 1/\\Delta x^2 + 1/\\Delta y^2$")]
    if runge_kutta:
        symbols.append(Symbol(r"\sigma", "safety factor of the default step"))
    text = (_SCHEME_TEXT[scheme] + " Each step ends in an incremental projection: the "
            "predictor takes the old pressure gradient, a Poisson equation for the increment "
            "$\\phi$ removes the divergence, and the pressure takes the increment. The "
            "scalars take the same steps.")
    after = ("On MAC2 the default step follows the narrowest cells, the velocity scale and "
             "the viscosity, and the smallest step over the viscosity's bounds, divided by "
             "the density's, and over each scalar's diffusivity. MAC4 takes 0.6 times MAC2's "
             "step with central convection, and the DGSEM a step of the same form from the "
             "spectral radii of its operators.")
    if runge_kutta:
        central, biased = _SAFETY[scheme]
        if o.discretization == "mac2" and o.convection != "central":
            safety = (f"$\\sigma$ is {biased} with an upwind-biased scheme, as here, and "
                      f"{central} with central convection. ")
        else:
            safety = (f"$\\sigma$ is {central} with central convection and {biased} with an "
                      "upwind-biased scheme. ")
        after = safety + after
    if scheme == "rk3cn" and o.viscosity != "constant":
        after += (" With a variable viscosity, RK3CN takes $\\nu_0 \\nabla^2 \\mathbf{u}$ "
                  "implicitly, $\\nu_0$ being 1.2 times the largest viscosity at the "
                  "substep's start, and the rest of the stress explicitly.")
    if scheme == "rk3cn" and o.problem == "turbulent_channel" and o.resolving:
        after += (" On the channel's cells clustered at its walls the script takes the step of "
                  "the package's example of the channel, `dt = 0.05`: the default, which the "
                  "narrowest cells set, would take some 430 000 steps to the steady state.")
    if scheme != "rk3cn" and o.turbulent:
        after += (" A turbulence model's viscosity has no bounds known beforehand, so the "
                  "explicit schemes have no default step with one: `dt` gives the step, within "
                  "the limit above over the range of $\\nu + \\nu_t$.")
    if o.density != "constant" and scheme != "euler":
        after += (" With a variable density the pressure term is split as Dodd & Ferrante "
                  "(2014) split it, which keeps the scheme second order in time.")
    if o.phase and o.fluids and scheme != "euler":
        after += (" With two fluids the pressure term is split as Dodd & Ferrante (2014) split "
                  "it, which keeps the scheme second order in time.")
    if not o.immiscible:
        return Section("Time stepping", text, tuple(equations), tuple(symbols), after)
    # The phase field is phi and the surface tension sigma: the pressure increment and the
    # safety factor take other symbols
    found = _renamed(Section("Time stepping", text, tuple(equations), tuple(symbols), after),
                     {r"\phi": r"\delta p", r"\sigma": "C"})
    if o.tracked:
        return replace(found, after=found.after + (
            " With a " + ("volume fraction" if o.vof else "level set") + " the step is held as well to $\\Delta / U$, so that each "
            "half-step moves the interface by at most half a cell at the velocity scale, and "
            "to capillary waves of the wavenumber $\\pi / \\Delta$, which the explicit "
            "surface tension carries."))
    return replace(found, after=found.after + (
        " With a phase field the step is held as well to its convection, to capillary waves "
        "of the wavenumber $\\pi / h$ on the narrowest cells, which the explicit capillary "
        "force carries, and with the explicit schemes to $\\varepsilon^4 / (2 M \\lambda)$, "
        "times a safety factor, by the $\\phi^3$ term."
        + (" Euler and AB2 convect $\\phi$ by central differences stably only where the "
           "diffusion $2 M \\lambda / \\varepsilon^2$ of its Cahn–Hilliard term holds the "
           "step to about $2 M \\lambda / (\\varepsilon U)^2$, far shorter than RK3's: a "
           "limiter lifts that bound." if scheme in ("euler", "ab2")
           and o.convection in ("central", "blend") else "")))


def _renamed(section: Section, names: dict[str, str]) -> Section:
    """section with each symbol named in names, in its equations, symbols and text, renamed."""
    def rename(text: str) -> str:
        for old, new in names.items():
            text = re.sub(re.escape(old) + r"(?![A-Za-z])", lambda _: new, text)
        return text
    return Section(rename(section.title), rename(section.text),
                   tuple(map(rename, section.equations)),
                   tuple(replace(symbol, tex=rename(symbol.tex)) for symbol in section.symbols),
                   rename(section.after))


# ── the package's problems ───────────────────────────────────────────────────

SYMBOL_STEP_RE = Symbol(r"\mathrm{Re}", "Reynolds number, $\\bar{u} H / \\nu$, of the mean "
                        "inflow velocity $\\bar{u} = 1$ and the channel's height $H = 1$",
                        "BackwardFacingStep:Re")
SYMBOL_STEP_L = Symbol("L", "length of the channel behind the step", "BackwardFacingStep:L")
SYMBOL_INLET = Symbol(r"L_{\mathrm{in}}", "length of the inlet channel ahead of the step",
                      "BackwardFacingStep:inlet")
SYMBOL_BLOCK = Symbol("B", "solid block below the inlet channel, whose east side is the step",
                      "BackwardFacingStep.blocks")
SYMBOL_HEIGHT = Symbol("H", "height of the cavity, in units of its width",
                       "DifferentiallyHeatedCavity:H")
SYMBOL_LAYER = Symbol("L", "length of the layer, in units of its height", "RayleighBenard:L")
SYMBOL_UP = Symbol(r"\mathbf{e}_y", "unit vector along $y$, against gravity")
SYMBOL_PERTURBATION = Symbol("a", "amplitude of the perturbation the temperature starts with",
                             "RayleighBenard:perturbation")
#: The package's type of each problem.
PROBLEM_TYPES = {"step": "BackwardFacingStep", "heated_cavity": "DifferentiallyHeatedCavity",
                 "rayleigh_benard": "RayleighBenard", "turbulent_channel": "TurbulentChannel",
                 "turbulent_step": "TurbulentBackwardStep", "static_drop": "StaticDrop",
                 "capillary_wave": "CapillaryWave", "rising_bubble": "RisingBubble",
                 "rayleigh_taylor": "RayleighTaylor", "dam_break": "DamBreak"}
_NO_SLIP = r"u = 0, \quad v = 0 \qquad \mathrm{at}\ "
_FLOWS = ("Its mass and momentum balance as the Navier–Stokes equations, with the convective "
          "term in divergence form, as the package discretizes it. `simulate` solves them, to a "
          "steady state or up to a time `tend`.")


def _step_sections(o: Options) -> list[Section]:
    """Gartling's backward-facing step, or Erturk's with an inlet channel ahead of it."""
    end = r"L_{\mathrm{in}} + L" if o.inlet else "L"
    size = (SYMBOL_STEP_L, SYMBOL_INLET) if o.inlet else (SYMBOL_STEP_L,)
    momentum = Section(
        "Mass and momentum",
        "An incompressible fluid flows through a channel behind a step of half its height: the "
        f"rectangle $(0, {end}) \\times (0, 1)$, the step at "
        + ("$x = L_{\\mathrm{in}}$" if o.inlet else "$x = 0$") + ". " + _FLOWS,
        (r"\nabla \cdot \mathbf{u} = 0", _MOMENTUM + r"\nu \nabla^2 \mathbf{u}",
         r"\nu = \frac{1}{\mathrm{Re}}"),
        (SYMBOL_U, SYMBOL_P, SYMBOL_T, SYMBOL_NU, SYMBOL_STEP_RE, *size),
        "The equations are nondimensional: the channel's height is the unit of length, and the "
        "mean inflow velocity that of velocity. `BackwardFacingStep()` is Gartling's (1990) "
        "benchmark, at $\\mathrm{Re} = 800$ and $L = 30$.")
    initial = Section("Initial condition", "The flow starts at rest, as `BackwardFacingStep` "
                      "has it.", (r"\mathbf{u}(x, y, 0) = \mathbf{0}",), ())
    equations = [_NO_SLIP + "y = 0",
                 r"\frac{\partial u}{\partial x} = 0, \quad \frac{\partial v}{\partial x} = 0, "
                 rf"\quad p = 0 \qquad \mathrm{{at}}\ x = {end}",
                 _NO_SLIP + "y = 1",
                 r"u = 24 \left(y - \frac{1}{2}\right) (1 - y), \quad v = 0 \qquad "
                 r"\mathrm{at}\ x = 0,\ \frac{1}{2} < y < 1"]
    text = ("The flow enters through the upper half of the west side with the parabola of mean "
            "1 and maximum $\\frac{3}{2}$ that `BackwardFacingStep` sets with an `Inflow`, and "
            "leaves through an outflow on the east side; the channel's walls are at rest.")
    if o.inlet:
        equations.append(_NO_SLIP.replace(r"\mathrm{at}", r"\mathrm{on}") + r"\partial B, "
                         r"\quad B = (0, L_{\mathrm{in}}) \times \left(0, \frac{1}{2}\right)")
        text += (" With an inlet channel, as Erturk (2008) has it, the parabola enters the channel "
                 "ahead of the step: the step is the east side of the block $B$ below it, a "
                 "`SolidBlock` whose sides are walls. MAC2 takes it with the explicit time "
                 "schemes only, as RK3CN solves for its viscous term, which the block's sides "
                 "would change, and on uniform cells, on whose grid lines its edges lie.")
    else:
        equations.append(_NO_SLIP + r"x = 0,\ 0 < y < \frac{1}{2}")
        text += " The lower half of the west side is the face of the step, a wall."
    conditions = Section(
        "Boundary conditions", text, tuple(equations), (SYMBOL_BLOCK,) if o.inlet else (),
        "An outflow holds $p = 0$, which fixes the constant the pressure is otherwise free to "
        "take.")
    return [momentum, initial, conditions]


def _buoyant_sections(o: Options) -> list[Section]:
    """The differentially heated cavity, or Rayleigh–Bénard convection, in free-fall units."""
    heated = o.problem == "heated_cavity"
    kind = PROBLEM_TYPES[o.problem]
    temperature = Symbol("T", "temperature, relative to the mean of the hot and cold walls', "
                         "in units of their difference", f"{kind}.scalars")
    kappa = Symbol(r"\kappa", "thermal diffusivity", "Scalar:diffusivity")
    rayleigh = Symbol(r"\mathrm{Ra}", "Rayleigh number, based on the "
                      + ("width of the cavity" if heated else "height of the layer"), f"{kind}:Ra")
    prandtl = Symbol(r"\mathrm{Pr}", "Prandtl number, $\\nu / \\kappa$", f"{kind}:Pr")
    width, height = ("1", "H") if heated else ("L", "1")
    turbulent = o.turbulent_convection
    viscous = (_TURBULENT_STRESS if turbulent else r"\nu \nabla^2 \mathbf{u}")
    momentum = Section(
        "Mass and momentum",
        "An incompressible fluid fills the " + ("cavity" if heated else "layer")
        + f" $(0, {width}) \\times (0, {height})$, heated "
        + ("from the side" if heated else "from below") + ". " + _FLOWS
        + " The buoyancy of the temperature $T$ drives the flow."
        + (_TURBULENT if turbulent else ""),
        (r"\nabla \cdot \mathbf{u} = 0",
         _MOMENTUM + viscous + r" + T\, \mathbf{e}_y",
         *((_STRAIN,) if turbulent else ()),
         r"\nu = \sqrt{\frac{\mathrm{Pr}}{\mathrm{Ra}}}"),
        (SYMBOL_U, SYMBOL_P, SYMBOL_T, SYMBOL_NU,
         *((SYMBOL_EDDY_VISCOSITY, SYMBOL_STRAIN) if turbulent else ()), rayleigh, prandtl,
         SYMBOL_HEIGHT if heated else SYMBOL_LAYER, temperature, SYMBOL_UP),
        "The equations are nondimensional, in the free-fall units of Christon, Gresho & Sutton "
        "(2002): the " + ("width of the cavity" if heated else "height of the layer")
        + " is the unit of length and the free-fall velocity that of velocity, and $T$ is the "
        "temperature relative to the mean of the hot and cold walls', in units of their "
        "difference, so that the walls are at $T = \\pm \\frac{1}{2}$. The buoyancy is the "
        "Boussinesq approximation that `Buoyancy()` sets, of expansion 1, gravity $(0, -1)$ and "
        "reference 0, which makes the force $T$ along $y$."
        + (" `DifferentiallyHeatedCavity(Ra = 0.86e6, Pr = 0.71, H = 2180 / 76.2)` is Betts & "
           "Bokhari's (2000) tall cavity, case 79 of the ERCOFTAC classic database, as the "
           "package's example sets it up: air between plates 76.2 mm apart and 2.18 m high, at "
           "a Rayleigh number on the width at which its core is fully turbulent. "
           f"`WithViscosity(problem, {_model_type(o)}())` gives it "
           f"{_MODEL_NAMES[o.viscosity]}, [eq:Turbulence model], whose eddy viscosity models "
           "the Reynolds stress but for its isotropic part" + _isotropic(o)
           + ", which $p$ takes up." if turbulent else ""))
    if turbulent:
        transport = Section(
            "Temperature transport",
            f"The temperature rides on the flow and diffuses. `{kind}` carries it as its "
            "scalar `T`, a `Scalar` whose `Buoyancy()` pushes the flow, in the momentum "
            "balance above. The turbulence carries heat too: its flux $-(\\nu_t / \\sigma_t) "
            "\\nabla T$ joins the molecular one, $\\sigma_t$ being `Scalar`'s "
            "`turbulent_prandtl`, 0.9 by default, the usual value for heat in air.",
            (r"\frac{\partial T}{\partial t} + \nabla \cdot (\mathbf{u}\, T) = \nabla \cdot "
             r"\left[\left(\kappa + \frac{\nu_t}{\sigma_t}\right) \nabla T\right]",
             r"\kappa = \frac{1}{\sqrt{\mathrm{Ra}\, \mathrm{Pr}}}"),
            (temperature, kappa, SYMBOL_TURBULENT_PRANDTL),
            "A run to a steady state waits for the temperature to settle too.")
    else:
        transport = Section(
            "Temperature transport",
            f"The temperature rides on the flow and diffuses. `{kind}` carries it as its "
            "scalar `T`, a `Scalar` whose `Buoyancy()` pushes the flow, in the momentum balance "
            "above.",
            (r"\frac{\partial T}{\partial t} + \nabla \cdot (\mathbf{u}\, T) = \kappa "
             r"\nabla^2 T",
             r"\kappa = \frac{1}{\sqrt{\mathrm{Ra}\, \mathrm{Pr}}}"),
            (temperature, kappa), "A run to a steady state waits for the temperature to settle "
            "too.")
    if heated:
        start_text, start, start_symbols = (_turbulence_start(o, "1") if turbulent else
                                            ("", [], []))
        initial = Section(
            "Initial condition", "The flow starts at rest at $T = 0$, as de Vahl Davis (1983) "
            "and Christon, Gresho & Sutton (2002) prescribe it." + start_text,
            (r"\mathbf{u}(x, y, 0) = \mathbf{0}", "T(x, y, 0) = 0", *start),
            tuple(start_symbols))
    else:
        wave = r"2 \pi" if o.periodic else r"\pi"
        initial = Section(
            "Initial condition",
            "The flow starts at rest from the conduction profile $T = \\frac{1}{2} - y$, "
            "perturbed by " + ("a pair of rolls a wavelength $L$ long" if o.periodic else
                               "one roll rising along the west wall")
            + ", of the amplitude $a$ that `RayleighBenard(perturbation = …)` sets.",
            (r"\mathbf{u}(x, y, 0) = \mathbf{0}",
             rf"T(x, y, 0) = \frac{{1}}{{2}} - y + a \cos({wave} x / L) \sin(\pi y)"),
            (SYMBOL_PERTURBATION,))
    periodic = not heated and o.periodic
    walls = ([_NO_SLIP + "y = 0", _NO_SLIP + f"x = {width}", _NO_SLIP + f"y = {height}",
              _NO_SLIP + "x = 0"] if not periodic else
             [_NO_SLIP + "y = 0", r"\mathbf{u}(0, y, t) = \mathbf{u}(L, y, t), \quad "
              r"p(0, y, t) = p(L, y, t)", _NO_SLIP + "y = 1"])
    conditions = Section(
        "Boundary conditions",
        ("Every wall is at rest: `DifferentiallyHeatedCavity` has the cavity's walls, without a "
         "lid." if heated else "The south and north walls are at rest, and the flow repeats "
         "along $x$ with the period $L$." if periodic else
         "Every wall is at rest: `RayleighBenard` has the cavity's walls, without a lid."),
        tuple(walls), (),
        "No side fixes the pressure, so it is determined only up to a constant, which the solver "
        "leaves out of its pressure equation.")
    hot, cold = r"T = \frac{1}{2} \qquad \mathrm{at}\ ", r"T = -\frac{1}{2} \qquad \mathrm{at}\ "
    if heated and o.ends == "conducting":
        sides = [r"T = \frac{1}{2} - x \qquad \mathrm{at}\ y = 0", cold + "x = 1",
                 r"T = \frac{1}{2} - x \qquad \mathrm{at}\ y = H", hot + "x = 0"]
        text = ("The west wall is hot and the east one cold, `Dirichlet(0.5)` and "
                "`Dirichlet(-0.5)`, and with `ends = :conducting` the south and north walls "
                "conduct heat perfectly, `Dirichlet((s, t) -> 0.5 - s)`: linear between the hot "
                "wall and the cold one, as nearly as Betts & Bokhari's (2000) partially "
                "conducting floor and ceiling are.")
    elif heated:
        sides = [r"\frac{\partial T}{\partial y} = 0 \qquad \mathrm{at}\ y = 0", cold + "x = 1",
                 r"\frac{\partial T}{\partial y} = 0 \qquad \mathrm{at}\ y = H", hot + "x = 0"]
        text = ("The west wall is hot and the east one cold, `Dirichlet(0.5)` and "
                "`Dirichlet(-0.5)`, and the south and north walls are insulated, `Neumann()`.")
    elif periodic:
        sides = [hot + "y = 0", "T(0, y, t) = T(L, y, t)", cold + "y = 1"]
        text = ("The south wall is hot and the north one cold, `Dirichlet(0.5)` and "
                "`Dirichlet(-0.5)`, and the temperature is periodic with the flow, `Periodic()`.")
    else:
        sides = [hot + "y = 0", r"\frac{\partial T}{\partial x} = 0 \qquad \mathrm{at}\ x = L",
                 cold + "y = 1", r"\frac{\partial T}{\partial x} = 0 \qquad \mathrm{at}\ x = 0"]
        text = ("The south wall is hot and the north one cold, `Dirichlet(0.5)` and "
                "`Dirichlet(-0.5)`, and the east and west walls are insulated, `Neumann()`.")
    temperature_conditions = Section("Temperature boundary conditions", text, tuple(sides), ())
    if not turbulent:
        return [momentum, transport, initial, conditions, temperature_conditions]
    model = [_turbulence_model(o), *([_near_wall(o)] if _has_near_wall(o) else [])]
    production = [_buoyant_production(o)] if o.viscosity != "spalart_allmaras" else []
    return [momentum, *model, transport, *production, initial, conditions,
            _turbulence_boundary_conditions(o), temperature_conditions]


# The two immiscible fluids of a phase field, as the package's PhaseField and TwoFluids have
# them, or of a volume fraction, as its VolumeOfFluid has them
SYMBOL_CHEMICAL = Symbol(r"\mu_c", "chemical potential of the phase field")
SYMBOL_MIXING = Symbol(r"\lambda", "mixing energy")
SYMBOL_CURVATURE = Symbol(r"\kappa", "curvature of the interface")
SYMBOL_SMOOTHED = Symbol(r"\bar{c}", "volume fraction smoothed over the $3 \\times 3$ cells "
                         "around each cell")
SYMBOL_NORMAL = Symbol("n", "coordinate normal to a wall")
SYMBOL_PHASE_P = Symbol("p", "pressure")
SYMBOL_CELL_SIDE = Symbol(r"\Delta", "side of the square cells")
#: Each problem of two fluids' box.
_PHASE_BOXES = {"static_drop": ("L", "L"), "capillary_wave": (r"\ell", "2H"),
                "rising_bubble": ("1", "2"), "rayleigh_taylor": ("1", "4"),
                "dam_break": ("L", "H")}
#: Each problem of two fluids' first fluid, at φ = 1 or c = 1, and its second.
_PHASE_FLUIDS = {"static_drop": ("the drop", "the fluid around it"),
                 "capillary_wave": ("the fluid below", "the fluid above"),
                 "rising_bubble": ("the fluid around the bubble", "the bubble"),
                 "rayleigh_taylor": ("the heavier fluid, above", "the lighter fluid, below"),
                 "dam_break": ("the water", "the air")}
#: The keyword that sets each problem's surface tension, where one does.
_TENSIONS = {"static_drop": "StaticDrop:tension", "capillary_wave": "CapillaryWave:tension",
             "rayleigh_taylor": "RayleighTaylor:tension"}


def _phase_symbols(o: Options) -> dict[str, Symbol]:
    """The symbols of a problem of two fluids, by name."""
    kind = PROBLEM_TYPES[o.problem]
    first, second = _PHASE_FLUIDS[o.problem]
    dam = o.problem == "dam_break"
    return {
        "phi": Symbol(r"\phi", f"phase field: 1 in {first}, -1 in {second}", f"{kind}.scalars"),
        "c": Symbol("c", f"volume fraction: the fraction of each cell that {first} fills",
                    f"{kind}.scalars"),
        "psi": Symbol(r"\psi", f"conservative level set: the volume fraction of {first}, "
                      "smoothed across the interface", f"{kind}.scalars"),
        "d": Symbol("d", f"signed distance from the interface, positive in {first}"),
        "eps_psi": Symbol(r"\varepsilon_\psi", "width of the level set's profile"),
        "w": Symbol("w", "width of the level set's profile, in cells, 1 by default",
                    "ConservativeLevelSet:width"),
        "M": Symbol("M", "mobility of the phase field", f"{kind}:mobility"),
        "eps": Symbol(r"\varepsilon", "width of the interface", f"{kind}:width"),
        "sigma": Symbol(r"\sigma", "surface tension" + (", in units of $\\hat{\\rho}_1 \\hat{g} "
                                                        "a^2$" if dam else ""),
                        _TENSIONS.get(o.problem, "")),
        "rho": Symbol(r"\rho_1, \rho_2", f"densities of {first} and {second}",
                      "" if dam else "TwoFluids:densities"),
        "mu": Symbol(r"\mu_1, \mu_2", f"dynamic viscosities of {first} and {second}",
                     "" if dam else "TwoFluids:viscosities"),
        "R": Symbol("R", "radius of the drop", "StaticDrop:R"),
        "L": (Symbol("L", "length of the tank, in units of the column's width", "DamBreak:length")
              if dam else Symbol("L", "side of the box", "StaticDrop:L")),
        "ell": Symbol(r"\ell", "wavelength of the wave, the box's length", "CapillaryWave:λ"),
        "H": (Symbol("H", "height of the tank, in units of the column's width", "DamBreak:height")
              if dam else Symbol("H", "depth of each fluid at rest", "CapillaryWave:H")),
        "a": Symbol("a_0", "amplitude of the interface's wave at first", f"{kind}:amplitude"),
        "g": Symbol("g", "gravity", "RisingBubble:gravity"),
        "A": Symbol("A", "Atwood number, $(\\rho_1 - \\rho_2) / (\\rho_1 + \\rho_2)$",
                    "RayleighTaylor:atwood"),
        "Re": Symbol(r"\mathrm{Re}", "Reynolds number, $1 / \\nu$, in units of the box's width "
                     "and of $\\sqrt{\\text{width} / g}$", "RayleighTaylor:reynolds"),
        "column": Symbol("a", "width of the water column, in metres", "DamBreak:a"),
        "gravity": Symbol(r"\hat{g}", "gravity, in metres per second squared", "DamBreak:g"),
        "densities": Symbol(r"\hat{\rho}_1, \hat{\rho}_2", "densities of water and air, in "
                            "kilograms per cubic metre", "DamBreak:ρ"),
        "viscosities": Symbol(r"\hat{\mu}_1, \hat{\mu}_2", "dynamic viscosities of water and "
                              "air, in pascal seconds", "DamBreak:μ"),
        "tension": Symbol(r"\hat{\sigma}", "surface tension between water and air, in newtons "
                          "per metre", "DamBreak:σ"),
    }


def _phase_momentum(o: Options) -> Section:
    """The mass and momentum of the two fluids: of the same density and viscosity, with the
    capillary force; or of their own, as TwoFluids gives them."""
    kind = PROBLEM_TYPES[o.problem]
    size = _phase_symbols(o)
    width, height = _PHASE_BOXES[o.problem]
    field, force, own = ((r"\phi", r"\mu_c \nabla \phi", "Phase field") if o.phase else
                         ("c", r"\sigma \kappa \nabla c", "Volume fraction") if o.vof else
                         (r"\psi", r"\sigma \kappa \nabla \psi", "Conservative level set"))
    text = (f"Two immiscible incompressible fluids fill the box $(0, {width}) \\times "
            f"(0, {height})$, told apart by the "
            + own.lower() + f" ${field}$. " + _FLOWS
            + f" The interface pulls on the flow with the capillary force ${force}$, "
            f"[eq:{own}].")
    gravity = {"rising_bubble": r" - g\, \mathbf{e}_y", "rayleigh_taylor": r" - \mathbf{e}_y",
               "dam_break": r" - \mathbf{e}_y"}.get(o.problem, "")
    interface = ((SYMBOL_CHEMICAL, size["phi"]) if o.phase else
                 (SYMBOL_CURVATURE, size["sigma"], size["c"] if o.vof else size["psi"]))
    if not o.fluids:
        equations = (r"\nabla \cdot \mathbf{u} = 0",
                     _MOMENTUM + r"\nu \nabla^2 \mathbf{u} + " + force)
        symbols = (SYMBOL_U, SYMBOL_PHASE_P, SYMBOL_T, SYMBOL_NU, *interface)
        after = (f"Both fluids have the density 1 and the kinematic viscosity $\\nu$, which "
                 f"`{kind}(viscosity = …)` sets"
                 + (", 0.1 by default." if o.problem == "static_drop" else
                    ", $1 / \\sqrt{3000}$ by default.")
                 + " The equations are nondimensional, and $p$ is the pressure, the density "
                 "being 1.")
        return Section("Mass and momentum", text, equations, symbols, after)
    density = Symbol(r"\rho", "density, varying across the interface between the fluids'")
    viscosity = Symbol(r"\mu", "dynamic viscosity, varying across the interface between the "
                       "fluids'")
    if o.phase:
        text += (" The fluids have densities and viscosities of their own, which vary across "
                 "the interface linearly in $\\phi$, clamped to $[-1, 1]$ so that its small "
                 "overshoots take neither below the lesser fluid's. Where the mobility carries "
                 "$\\phi$ across the interface, mass moves with it, at the flux $\\mathbf{J}$ "
                 "that Dong & Shen (2012) add, which keeps the balance of kinetic energy.")
        equations = [r"\nabla \cdot \mathbf{u} = 0",
                     r"\frac{\partial \mathbf{u}}{\partial t} + \nabla \cdot (\mathbf{u} "
                     r"\otimes \mathbf{u}) = \frac{1}{\rho} \left(-\nabla p + \nabla \cdot "
                     r"[2 \mu\, \mathbf{S}(\mathbf{u})] + \mu_c \nabla \phi - \mathbf{J} \cdot "
                     r"\nabla \mathbf{u}\right)" + gravity,
                     _STRAIN,
                     r"\rho = \frac{\rho_1 + \rho_2}{2} + \frac{\rho_1 - \rho_2}{2}\, "
                     r"\hat{\phi}, \quad \mu = \frac{\mu_1 + \mu_2}{2} + \frac{\mu_1 - \mu_2}{2}"
                     r"\, \hat{\phi}, \quad \hat{\phi} = \max(-1, \min(1, \phi))",
                     r"\mathbf{J} = -\frac{\rho_1 - \rho_2}{2}\, M \nabla \mu_c"]
        symbols = [SYMBOL_U, SYMBOL_PHASE_P, SYMBOL_T, density, viscosity, SYMBOL_STRAIN,
                   SYMBOL_CHEMICAL, Symbol(r"\mathbf{J}", "mass flux of the mobility's "
                                           "diffusion"),
                   size["phi"], size["rho"], size["mu"], size["M"]]
    elif o.level_set:
        text += (" The fluids have densities and viscosities of their own: across the "
                 "interface the density varies linearly and the viscosity harmonically in "
                 "$\\hat{\\psi}$, the level set clamped to $[0, 1]$, the harmonic mean keeping "
                 "the shear stress across the interface continuous.")
        equations = [r"\nabla \cdot \mathbf{u} = 0",
                     r"\frac{\partial \mathbf{u}}{\partial t} + \nabla \cdot (\mathbf{u} "
                     r"\otimes \mathbf{u}) = \frac{1}{\rho} \left(-\nabla p + \nabla \cdot "
                     r"[2 \mu\, \mathbf{S}(\mathbf{u})] + \sigma \kappa \nabla \psi\right)"
                     + gravity,
                     _STRAIN,
                     r"\rho = \rho_2 + (\rho_1 - \rho_2)\, \hat{\psi}, \quad \frac{1}{\mu} = "
                     r"\frac{\hat{\psi}}{\mu_1} + \frac{1 - \hat{\psi}}{\mu_2}, \quad "
                     r"\hat{\psi} = \max(0, \min(1, \psi))"]
        symbols = [SYMBOL_U, SYMBOL_PHASE_P, SYMBOL_T, density, viscosity, SYMBOL_STRAIN,
                   SYMBOL_CURVATURE, size["sigma"], size["psi"],
                   Symbol(r"\hat{\psi}", "level set clamped to $[0, 1]$"), size["rho"],
                   size["mu"]]
    else:
        text += (" The fluids have densities and viscosities of their own: across the "
                 "interface the density varies linearly in $\\bar{c}$, the volume fraction "
                 "smoothed over the $3 \\times 3$ cells around each cell, and the viscosity "
                 "harmonically in $c$, the mean that keeps the shear stress across the "
                 "interface continuous.")
        equations = [r"\nabla \cdot \mathbf{u} = 0",
                     r"\frac{\partial \mathbf{u}}{\partial t} + \nabla \cdot (\mathbf{u} "
                     r"\otimes \mathbf{u}) = \frac{1}{\rho} \left(-\nabla p + \nabla \cdot "
                     r"[2 \mu\, \mathbf{S}(\mathbf{u})] + \sigma \kappa \nabla c\right)" + gravity,
                     _STRAIN,
                     r"\rho = \rho_2 + (\rho_1 - \rho_2)\, \bar{c}, \quad \frac{1}{\mu} = "
                     r"\frac{c}{\mu_1} + \frac{1 - c}{\mu_2}"]
        symbols = [SYMBOL_U, SYMBOL_PHASE_P, SYMBOL_T, density, viscosity, SYMBOL_STRAIN,
                   SYMBOL_CURVATURE, size["sigma"], size["c"], SYMBOL_SMOOTHED, size["rho"],
                   size["mu"]]
    if o.problem == "rayleigh_taylor":
        equations.append(r"\rho_{1,2} = 1 \pm A, \quad \mu_{1,2} = \nu\, \rho_{1,2}, \quad "
                         r"\nu = \frac{1}{\mathrm{Re}}")
        symbols += [SYMBOL_UP, size["A"], SYMBOL_NU, size["Re"]]
        after = ("The equations are nondimensional: the box's width is the unit of length and "
                 "$\\sqrt{\\text{width} / g}$ that of time, so that gravity is 1. "
                 "`RayleighTaylor(atwood = 0.5, reynolds = 3000)` gives both fluids the "
                 "kinematic viscosity $\\nu$.")
    elif o.problem == "dam_break":
        equations.append(r"\rho_1 = 1, \quad \rho_2 = \frac{\hat{\rho}_2}{\hat{\rho}_1}, \quad "
                         r"\mu_{1,2} = \frac{\hat{\mu}_{1,2}}{\hat{\rho}_1\, a \sqrt{\hat{g} a}}, "
                         r"\quad \sigma = \frac{\hat{\sigma}}{\hat{\rho}_1 \hat{g} a^2}")
        symbols += [SYMBOL_UP, size["densities"], size["viscosities"], size["column"],
                    size["gravity"], size["tension"]]
        after = ("The equations are nondimensional, as Martin & Moyce (1952) have them: the "
                 "column's width $a$ is the unit of length and $\\sqrt{a / \\hat{g}}$ that of "
                 "time, so that gravity is 1. `DamBreak()` takes water's and air's densities, "
                 "viscosities and surface tension at 20 degrees Celsius, in a column 0.05715 "
                 "metres wide under the gravity 9.81.")
    elif o.problem == "rising_bubble":
        symbols += [size["g"], SYMBOL_UP]
        after = ("`RisingBubble(case = 1)` is the first case of Hysing et al.'s (2009) "
                 "benchmark: densities 1000 and 100, viscosities 10 and 1, and surface tension "
                 "24.5, under the gravity $g = 0.98$; `case = 2` has densities 1000 and 1, "
                 "viscosities 10 and 0.1, and surface tension 1.96.")
    else:
        after = ("`StaticDrop(fluids = …)` with `TwoFluids(densities = (1.0, 0.1), "
                 "viscosities = (0.1, 0.01))` gives the drop ten times the density and "
                 "viscosity of the fluid around it, as the package's example of the drop has "
                 "them.")
    return Section("Mass and momentum", text, tuple(equations), tuple(symbols),
                   after + " $p$ is the pressure, and $\\rho$ and $\\mu$ the fluids' own.")


def _phase_field(o: Options) -> Section:
    """The Cahn–Hilliard equation of the phase field, as the package's PhaseField has it."""
    kind = PROBLEM_TYPES[o.problem]
    size = _phase_symbols(o)
    after = ("The chemical potential is the derivative of the free energy "
             "$\\lambda \\int (|\\nabla \\phi|^2 / 2 + (\\phi^2 - 1)^2 / (4 \\varepsilon^2))$. "
             "The equation conserves $\\int \\phi$: the fluids keep their volumes, but for "
             "shifts of $\\phi$ off $\\pm 1$ an interface's width wide near a curved interface.")
    if o.problem in ("static_drop", "rising_bubble"):
        after += (" At rest $\\mu_c$ is a constant $\\mu_0$ and $p = \\mu_0 \\phi$ plus a "
                  "constant, so the pressure inside a drop of radius $R$ exceeds the pressure "
                  "outside it by $2 \\mu_0$, which tends to $\\sigma / R$, Laplace's law, as "
                  "$\\varepsilon / R$ does to zero.")
    return Section(
        "Phase field",
        f"The phase field $\\phi$ is 1 in {_PHASE_FLUIDS[o.problem][0]} and -1 in "
        f"{_PHASE_FLUIDS[o.problem][1]}. `{kind}` carries it as its scalar $\\phi$, a "
        "`PhaseField`: a `Scalar` with a `CahnHilliard`, whose Cahn–Hilliard equation "
        "convects it and diffuses it at the mobility $M$ down the gradient of its chemical "
        "potential $\\mu_c$. Across a flat interface at rest "
        "$\\phi = \\tanh(n / (\\sqrt{2}\\, \\varepsilon))$, $n$ the distance from it, which "
        "makes $\\mu_c = 0$ and the free energy per unit length of interface the surface "
        "tension $\\sigma$.",
        (r"\frac{\partial \phi}{\partial t} + \nabla \cdot (\mathbf{u}\, \phi) = "
         r"M \nabla^2 \mu_c",
         r"\mu_c = \frac{\lambda}{\varepsilon^2} (\phi^3 - \phi) - \lambda \nabla^2 \phi",
         r"\lambda = \frac{3 \sigma \varepsilon}{2 \sqrt{2}}"),
        (size["phi"], SYMBOL_CHEMICAL, size["M"], size["eps"], SYMBOL_MIXING, size["sigma"]),
        after)


def _volume_fraction(o: Options) -> Section:
    """The volume fraction's transport, as the package's VolumeOfFluid has it."""
    size = _phase_symbols(o)
    first, second = _PHASE_FLUIDS[o.problem]
    made = "`DamBreak`" if o.problem == "dam_break" else f"`{PROBLEM_TYPES[o.problem]}(vof = true)`"
    after = ("MAC2 takes the curvature and the force at the faces where the pressure gradient "
             "acts, so that the pressure can balance the force exactly, the balanced force of "
             "Francois et al. (2006): at rest with a uniform curvature $p = \\sigma \\kappa c$ "
             "plus a constant.")
    if o.problem in ("static_drop", "rising_bubble"):
        after += (" The pressure inside a drop of radius $R$ then exceeds the pressure outside "
                  "it by $\\sigma / R$, Laplace's law.")
    return Section(
        "Volume fraction",
        f"The volume fraction $c$ is the fraction of each cell that {first} fills: 1 in it, 0 in "
        f"{second}, and between them in the cells the interface crosses. {made} carries it as "
        "its scalar $c$, a `VolumeOfFluid`, which the flow carries without diffusion, so that "
        "the interface stays sharp. The surface tension $\\sigma$ pulls on the flow with the "
        "force $\\sigma \\kappa \\nabla c$, $\\kappa$ being the interface's curvature.",
        (r"\frac{\partial c}{\partial t} + \nabla \cdot (\mathbf{u}\, c) = 0",
         r"\kappa = -\nabla \cdot \frac{\nabla c}{|\nabla c|}"),
        (size["c"], SYMBOL_CURVATURE, size["sigma"]),
        after)


def _level_set(o: Options) -> Section:
    """The conservative level set's transport, as the package's ConservativeLevelSet has it."""
    size = _phase_symbols(o)
    first, second = _PHASE_FLUIDS[o.problem]
    made = f"`{PROBLEM_TYPES[o.problem]}(level_set = true)`"
    after = ("The interface is the contour $\\psi = 1/2$. MAC2 takes the curvature and the "
             "force at the faces where the pressure gradient acts, as it does a volume "
             "fraction's, so that the pressure can balance the force: at rest with a uniform "
             "curvature $p = \\sigma \\kappa \\psi$ plus a constant.")
    if o.problem in ("static_drop", "rising_bubble"):
        after += (" The pressure inside a drop of radius $R$ then exceeds the pressure outside "
                  "it by $\\sigma / R$, Laplace's law.")
    return Section(
        "Conservative level set",
        f"The conservative level set $\\psi$ of Olsson & Kreiss (2005) is the volume fraction "
        f"of {first} smoothed across the interface: 1 in it, 0 in {second}, and between them "
        "a profile $\\varepsilon_\\psi$ wide, $w$ cells. "
        f"{made} carries it as its scalar $\\psi$, a `ConservativeLevelSet`, which the flow "
        "carries in flux form without diffusion, so that each fluid's volume is conserved, and "
        "which a reinitialization brings back to its profile as the flow smears it. The "
        "surface tension $\\sigma$ pulls on the flow with the force "
        "$\\sigma \\kappa \\nabla \\psi$, $\\kappa$ being the curvature of the interface, "
        "taken from the signed distance $d$ that inverts the profile.",
        (r"\frac{\partial \psi}{\partial t} + \nabla \cdot (\mathbf{u}\, \psi) = 0",
         r"\psi = \frac{1}{2} \left[1 + \tanh\left(\frac{d}{2 \varepsilon_\psi}\right)\right], "
         r"\quad \varepsilon_\psi = w \Delta",
         r"\kappa = -\nabla \cdot \frac{\nabla d}{|\nabla d|}, \quad d = \varepsilon_\psi "
         r"\ln \frac{\psi}{1 - \psi}"),
        (size["psi"], size["d"], size["eps_psi"], size["w"], SYMBOL_CELL_SIDE, SYMBOL_CURVATURE,
         size["sigma"]),
        after)


#: Each phase-field problem's phase field at first.
_PHASE_INITIAL = {
    "static_drop": (r"\phi(x, y, 0) = \tanh\left(\frac{R - r}{\sqrt{2}\, \varepsilon}\right), "
                    r"\quad r = \sqrt{\left(x - \frac{L}{2}\right)^2 + "
                    r"\left(y - \frac{L}{2}\right)^2}"),
    "capillary_wave": (r"\phi(x, y, 0) = \tanh\left(\frac{H + a_0 \cos(2 \pi x / \ell) - y}"
                       r"{\sqrt{2}\, \varepsilon}\right)"),
    "rising_bubble": (r"\phi(x, y, 0) = -\tanh\left(\frac{1/4 - r}{\sqrt{2}\, \varepsilon}"
                      r"\right), \quad r = \sqrt{\left(x - \frac{1}{2}\right)^2 + "
                      r"\left(y - \frac{1}{2}\right)^2}"),
    "rayleigh_taylor": (r"\phi(x, y, 0) = \tanh\left(\frac{y - 2 - a_0 \cos(2 \pi x)}"
                        r"{\sqrt{2}\, \varepsilon}\right)"),
}
#: Each volume fraction's problem's volume fraction at first.
_FRACTION_INITIAL = {
    "static_drop": (r"c(x, y, 0) = 1\ \mathrm{where}\ r < R,\ 0\ \mathrm{elsewhere}, \quad "
                    r"r = \sqrt{\left(x - \frac{L}{2}\right)^2 + \left(y - \frac{L}{2}\right)^2}"),
    "rising_bubble": (r"c(x, y, 0) = 1\ \mathrm{where}\ r > \frac{1}{4},\ 0\ \mathrm{elsewhere},"
                      r" \quad r = \sqrt{\left(x - \frac{1}{2}\right)^2 + "
                      r"\left(y - \frac{1}{2}\right)^2}"),
    "dam_break": r"c(x, y, 0) = 1\ \mathrm{where}\ x < 1,\ y < 2,\ 0\ \mathrm{elsewhere}",
}
#: Each conservative level set's problem's level set at first, in one equation or more.
_LEVEL_SET_INITIAL = {
    "static_drop": (r"\psi(x, y, 0) = \frac{1}{2} \left[1 + \tanh\left(\frac{R - r}"
                    r"{2 \varepsilon_\psi}\right)\right], \quad r = \sqrt{\left(x - \frac{L}{2}"
                    r"\right)^2 + \left(y - \frac{L}{2}\right)^2}"),
    "rising_bubble": (r"\psi(x, y, 0) = \frac{1}{2} \left[1 + \tanh\left(\frac{r - 1/4}"
                      r"{2 \varepsilon_\psi}\right)\right], \quad r = \sqrt{\left(x - "
                      r"\frac{1}{2}\right)^2 + \left(y - \frac{1}{2}\right)^2}"),
    "dam_break": (r"\psi(x, y, 0) = \frac{1}{2} \left[1 + \tanh\left(\frac{d}"
                  r"{2 \varepsilon_\psi}\right)\right]",
                  r"d = -\max(x - 1, y - 2)\ \mathrm{but}\ d = -\sqrt{(x - 1)^2 + "
                  r"(y - 2)^2}\ \mathrm{where}\ x > 1,\ y > 2"),
}
def _initial_level_set(problem: str) -> tuple[str, ...]:
    """A conservative level set's problem's level set at first, as a tuple of equations."""
    found = _LEVEL_SET_INITIAL[problem]
    return (found,) if isinstance(found, str) else found


#: How each problem's interface starts, in words.
_PHASE_START = {
    "static_drop": "a circle of radius $R$ at the centre of the box",
    "capillary_wave": "a wave of amplitude $a_0$ about $y = H$, a wavelength $\\ell$ long",
    "rising_bubble": "a circle of radius 1/4 centred at $(1/2, 1/2)$",
    "rayleigh_taylor": "a wave of amplitude $a_0$ about $y = 2$, the box's width long",
    "dam_break": "the side of a column of water 1 wide and 2 high against the west wall",
}


def _phase_sides(o: Options) -> tuple[list[str], list[str]]:
    """The velocity's and the phase field's, or the volume fraction's, conditions on the sides
    of the box."""
    width, height = _PHASE_BOXES[o.problem]
    field = r"\phi" if o.phase else "c" if o.vof else r"\psi"
    no_flux = (r"\frac{\partial \phi}{\partial n} = 0, \quad \frac{\partial \mu_c}{\partial n} "
               r"= 0 \qquad \mathrm{at}\ " if o.phase else
               rf"\frac{{\partial {field}}}{{\partial n}} = 0 \qquad \mathrm{{at}}\ ")
    x_periodic = (rf"\mathbf{{u}}(0, y, t) = \mathbf{{u}}({width}, y, t), \quad "
                  rf"p(0, y, t) = p({width}, y, t)")
    if o.problem == "static_drop" and o.periodic:
        return ([x_periodic, r"\mathbf{u}(x, 0, t) = \mathbf{u}(x, L, t), \quad "
                 r"p(x, 0, t) = p(x, L, t)"],
                [rf"{field}(0, y, t) = {field}(L, y, t), \quad "
                 rf"{field}(x, 0, t) = {field}(x, L, t)"])
    if o.problem in ("static_drop", "dam_break"):
        return ([_NO_SLIP + f"x = 0,\\ {width}", _NO_SLIP + f"y = 0,\\ {height}"],
                [no_flux + f"x = 0,\\ {width}", no_flux + f"y = 0,\\ {height}"])
    periodic_field = rf"{field}(0, y, t) = {field}({width}, y, t)"
    if o.problem == "capillary_wave":
        return ([r"\frac{\partial u}{\partial y} = 0, \quad v = 0 \qquad \mathrm{at}\ "
                 r"y = 0,\ 2H", x_periodic],
                [no_flux + "y = 0,\\ 2H", periodic_field])
    if o.problem == "rising_bubble":
        return ([_NO_SLIP + "y = 0,\\ 2", r"u = 0, \quad \frac{\partial v}{\partial x} = 0 "
                 r"\qquad \mathrm{at}\ x = 0,\ 1"],
                [no_flux + "y = 0,\\ 2", no_flux + "x = 0,\\ 1"])
    return ([_NO_SLIP + "y = 0,\\ 4", x_periodic], [no_flux + "y = 0,\\ 4", periodic_field])


#: How each problem's sides hold the velocity, in words.
_PHASE_WALLS = {
    "capillary_wave": ("The south and north walls are free-slip, and the flow repeats along "
                       "$x$ with the wavelength $\\ell$."),
    "rising_bubble": "The south and north walls are no-slip and the east and west free-slip.",
    "rayleigh_taylor": ("The south and north walls are no-slip, and the flow repeats along "
                        "$x$ with the box's width."),
    "dam_break": "Every wall of the tank is at rest and no-slip.",
}


def _phase_sections(o: Options) -> list[Section]:
    """Two immiscible fluids, told apart by a phase field: the static drop, the capillary
    wave, the rising bubble, or the Rayleigh–Taylor instability; or by a volume fraction: the
    static drop, the rising bubble, or the dam break."""
    kind = PROBLEM_TYPES[o.problem]
    size = _phase_symbols(o)
    starts = {"static_drop": ("R", "L"), "capillary_wave": ("H", "a", "ell"),
              "rising_bubble": (), "rayleigh_taylor": ("a",), "dam_break": ()}[o.problem]
    initial = Section(
        "Initial condition",
        f"Both fluids start at rest, the interface {_PHASE_START[o.problem]}, "
        + (f"the profile across it a flat interface's, as `{kind}` sets it." if o.phase else
           f"as `{kind}` sets it: MAC2 starts each cell from the fraction of it that the first "
           "fluid fills." if o.vof else
           f"as `{kind}` sets it: MAC2 starts each cell from the profile at its centre."),
        (r"\mathbf{u}(x, y, 0) = \mathbf{0}",
         *((_PHASE_INITIAL[o.problem],) if o.phase else (_FRACTION_INITIAL[o.problem],)
           if o.vof else _initial_level_set(o.problem))),
        tuple(size[name] for name in starts))
    flow, phase = _phase_sides(o)
    periodic = o.problem == "static_drop" and o.periodic
    walls = ("The box is periodic along $x$ and $y$, with the period $L$."
             if periodic else "Every wall is at rest and no-slip."
             if o.problem == "static_drop" else _PHASE_WALLS[o.problem])
    conditions = Section(
        "Boundary conditions", walls, tuple(flow),
        (size["L"], size["H"]) if o.problem == "dam_break" else (),
        "No side fixes the pressure, so it is determined only up to a constant, which the "
        "solver leaves out of its pressure equation.")
    name = "phase field" if o.phase else "volume fraction" if o.vof else "level set"
    through = ("Neither $\\phi$ nor $\\mu_c$ flows through a wall" if o.phase else
               "No fluid crosses a wall")
    phase_conditions = Section(
        name[0].upper() + name[1:] + " boundary conditions",
        f"The {name} is periodic with the flow, `Periodic()`." if periodic else
        through + ", `Neumann()`, so that the interface meets it at right angles"
        + (f", and the {name} is periodic with the flow, `Periodic()`."
           if o.condition("east") == "periodic" else "."),
        tuple(phase), () if periodic else (SYMBOL_NORMAL,))
    middle = (_phase_field(o) if o.phase else _volume_fraction(o) if o.vof else _level_set(o))
    return [_phase_momentum(o), middle, initial,
            conditions, phase_conditions]


def _phase_stepping(o: Options) -> Section:
    """How MAC2 steps the phase field, with each step of the flow."""
    if o.time_scheme == "rk3cn":
        text = ("RK3CN takes the $\\phi^3$ term in a predictor–corrector and the terms linear "
                "in $\\phi$ with Crank–Nicolson, second order in time.")
    else:
        name = {"euler": "Euler", "ab2": "AB2", "rk3": "RK3"}[o.time_scheme]
        text = (f"{name} takes the $\\phi^3$ term explicitly and the "
                "terms linear in $\\phi$ by backward Euler over each "
                + ("substep" if o.time_scheme == "rk3" else "step")
                + ", first order in time: RK3CN alone is second order with a phase field.")
    return Section(
        "Stepping the phase field",
        "The phase field takes the steps of the flow, convected by its scheme, with its "
        "Cahn–Hilliard term split into the $\\phi^3$ term and the terms linear in $\\phi$. "
        + text,
        (r"\frac{\partial \phi}{\partial t} = -\nabla \cdot (\mathbf{u}\, \phi) + "
         r"\frac{M \lambda}{\varepsilon^2} \nabla^2 \phi^3 - \frac{M \lambda}{\varepsilon^2} "
         r"\nabla^2 \phi - M \lambda \nabla^4 \phi",),
        (),
        "MAC2 holds $\\phi$ at the centres of the cells and takes each Laplacian with the "
        "five-point stencil, $\\nabla^4$ as two of them, which lets the implicit solve and the "
        "explicit terms take the same one. The capillary force $\\mu_c \\nabla \\phi$ is "
        "explicit.")


def _vof_stepping(o: Options) -> Section:
    """How MAC2 moves the volume fraction, and takes its curvature, with each step."""
    equations = [r"c_i' = c_i - (F_{i+1/2} - F_{i-1/2}) + \tilde{c}_i\, (s_{i+1/2} - "
                 r"s_{i-1/2}), \quad s = \frac{u\, \Delta t}{2 \Delta}",
                 r"\kappa = -\frac{h''}{(1 + h'^2)^{3/2}\, \Delta}, \quad h' = \frac{h_+ - h_-}"
                 r"{2}, \quad h'' = h_+ - 2 h_0 + h_-",
                 r"f_{i+1/2} = \sigma \kappa_{i+1/2}\, \frac{c_{i+1} - c_i}{\Delta}"]
    symbols = [Symbol("c_i, c_i'", "volume fraction of the $i$-th cell along a sweep, before "
                      "and after it"),
               Symbol("F_{i+1/2}, F_{i-1/2}", "volumes of the first fluid, in cells, that cross "
                      "the cell's faces in the half-step"),
               Symbol(r"\tilde{c}_i", "1 where the cell is more than half full at the "
                      "half-step's start, 0 elsewhere"),
               Symbol("s", "Courant number of a face over the half-step"),
               SYMBOL_CELL_SIDE,
               Symbol("h_-, h_0, h_+", "heights of the interface in the columns through the "
                      "cell and its two neighbours"),
               Symbol("h', h''", "first and second differences of the heights"),
               Symbol(r"f_{i+1/2}, \kappa_{i+1/2}", "surface tension's force and curvature at "
                      "face $i + 1/2$")]
    after = ("The curvature comes from Popinet's (2009) height functions, in each cell the "
             "interface crosses: the columns through it and its two neighbours across the "
             "direction nearest the normal give the heights, and where they do not, a parabola "
             "fitted to the interface's positions does. At a face the curvature is the mean of "
             "its two cells', and the force takes the difference of $c$ across it as the "
             "pressure gradient does, which balances them.")
    if o.fluids:
        equations.append(r"\bar{c}_{i,j} = \frac{1}{16} \sum_{k, l = -1}^{1} 2^{2 - |k| - |l|}"
                         r"\, c_{i+k, j+l}")
        symbols.append(Symbol(r"\bar{c}_{i,j}", "smoothed volume fraction of cell $(i, j)$, "
                              "from which the density follows"))
        after += (" The density of two fluids follows $\\bar{c}$, $c$ smoothed with the "
                  "weights 4 at the centre, 2 at the sides and 1 at the corners, as Basilisk's "
                  "filtered option has it, and every projection is settled, by conjugate "
                  "gradients that the fast pressure solve preconditions, rather than "
                  "extrapolated: across the sharp interface the split pressure's error grows.")
    return Section(
        "Tracking the volume fraction",
        "MAC2 holds $c$ at the centres of square cells and reconstructs the interface in each "
        "cell it crosses as a straight segment (PLIC), its normal from the $3 \\times 3$ cells "
        "around and its position from $c$. It moves the fluids across the faces "
        "geometrically, half a step at each step's start with the velocity there and half at "
        "its end with the new velocity, one direction after the other, with Weymouth & Yue's "
        "(2010) correction $\\tilde{c}_i$, which keeps $c$ within $[0, 1]$ while "
        "$|s| \\leq 1/2$ and conserves each fluid's volume to rounding error; a half-step whose "
        "largest $|s|$ exceeds 1/2 is split into equal parts. The flow's terms in between take "
        "the fluids' density, viscosity and curvature halfway through the step.",
        tuple(equations), tuple(symbols), after)


def _level_set_stepping(o: Options) -> Section:
    """How MAC2 carries and reinitializes the conservative level set, and takes its curvature,
    with each step."""
    first = _PHASE_FLUIDS[o.problem][0]
    equations = [r"\frac{\partial \psi}{\partial \tau} + \nabla \cdot [\psi (1 - \psi)\, "
                 r"\mathbf{n}] = \varepsilon_\psi \nabla^2 \psi, \quad \mathbf{n} = "
                 r"\frac{\nabla \bar{\psi}}{|\nabla \bar{\psi}|}",
                 r"\tau = \frac{\max(|u|, |v|)\, \Delta t}{4}",
                 r"\kappa_i = \frac{\kappa}{1 + d\, \kappa}",
                 r"f_{i+1/2} = \sigma \kappa_{i+1/2}\, \frac{\psi_{i+1} - \psi_i}{\Delta}"]
    symbols = [Symbol(r"\tau", "pseudo-time of the reinitialization"),
               Symbol(r"\mathbf{n}", f"unit normal to the interface, toward {first}"),
               Symbol(r"\bar{\psi}", "level set smoothed twice, with the weights 4 at the "
                      "centre, 2 at the sides and 1 at the corners of the $3 \\times 3$ cells"),
               Symbol(r"\kappa_i", "curvature of the interface at the cell, brought to it "
                      "along the normal"),
               Symbol(r"f_{i+1/2}, \kappa_{i+1/2}", "surface tension's force and curvature at "
                      "face $i + 1/2$")]
    after = ("At each face $\\psi (1 - \\psi)$ is the mean of the two cells'. The normals come "
             "from $\\psi$ smoothed and are held over the pseudo-time: from $\\psi$ itself the "
             "compression gathers what the flow leaves behind the interface into droplets, as "
             "Desjardins, Moureau & Pitsch (2008) found too. The curvature comes from $d$ by "
             "central differences, in the cells where $10^{-6} < \\psi < 1 - 10^{-6}$; at a "
             "face it is the mean of its two cells', and the force takes the difference of "
             "$\\psi$ across it as the pressure gradient does, which balances them.")
    if o.fluids:
        after += (" With two fluids every projection is settled, by conjugate gradients that "
                  "the fast pressure solve preconditions, rather than extrapolated, as with a "
                  "volume fraction.")
    return Section(
        "Tracking the level set",
        "MAC2 holds $\\psi$ at the centres of square cells. It carries $\\psi$ half a step at "
        "each step's start with the velocity there and half at its end with the new velocity, "
        "by Shu & Osher's three-stage Runge–Kutta scheme with the scalars' van Leer fluxes, in "
        "as many equal parts as keep $(\\max |u| + \\max |v|)\\, \\Delta t / (2 \\Delta)$ "
        "within 1/2 in each: $\\psi$ stays within $[0, 1]$ and each fluid's volume is conserved "
        "to rounding error. After each half-step Olsson & Kreiss's equation, whose steady state "
        "across a flat interface is the profile, sharpens $\\psi$ again over the pseudo-time "
        "$\\tau$, half the largest distance that a fluid moves in the half-step, so that fluids "
        "at rest are not reinitialized, by forward Euler in pseudo-steps of at most "
        "$\\Delta / (8 \\max(1, w))$. The flow's terms in between take the fluids' density, "
        "viscosity and curvature halfway through the step.",
        tuple(equations), tuple(symbols), after)


SYMBOL_TURBULENT_PRANDTL = Symbol(r"\sigma_t", "turbulent Prandtl number",
                                  "Scalar:turbulent_prandtl")


def _buoyant_production(o: Options) -> Section:
    """How the temperature's stratification produces or destroys turbulence."""
    second = _fields(o)[1]
    if o.viscosity in K_OMEGA_MODELS:
        term = (r"\frac{\omega}{k} \left[(\alpha + 1)\, C_3 - 1\right] G")
        added = ("the term the k-ε models' makes of $\\omega$'s equation with $\\varepsilon = "
                 "\\beta^* k \\omega$, $\\alpha$ being " + ("the model's" if o.viscosity ==
                                                         "k_omega" else "SST's, blended by $F_1$"))
    else:
        term = rf"C_1 C_3 \frac{{{second}}}{{k}} G"
        added = "its shear production's term with $C_3 G$ in place of $P_k$"
    return Section(
        "Buoyant production",
        "The buoyancy works against the turbulent flux of heat, $-(\\nu_t / \\sigma_t) \\nabla "
        "T$: where hot fluid lies under cold it produces $k$ at the rate $G$, and where the "
        "fluid is stably stratified, cold under hot, it destroys it. $k$'s equation, "
        f"[eq:Turbulence model], gains $G$, and ${second}$'s gains "
        f"$P_{{\\mathrm{{b}}}}$: {added}. $C_3$ is near 1 in a layer rising or "
        "falling along a wall, the velocity along gravity, and near 0 in one flowing across it, "
        "as along the floor and the ceiling.",
        (r"G = \nu_t B, \quad B = -\frac{1}{\sigma_t} \frac{\partial T}{\partial y}",
         rf"P_{{\mathrm{{b}}}} = {term}, \quad C_3 = \tanh \frac{{|v|}}{{|u|}}"),
        (Symbol("G", "production of $k$ by the buoyancy"),
         Symbol("B", "production of $k$ by the buoyancy per unit of $\\nu_t$"),
         Symbol(r"P_{\mathrm{b}}", "the buoyancy's term in the model's second equation"),
         Symbol("C_3", "weight of the buoyancy's term in the second field's equation"),
         SYMBOL_TURBULENT_PRANDTL),
        "Each term joins its field's explicit rate where it is positive; where it is negative "
        "it becomes a rate of destruction, the term over the field, implicit with the rest, "
        "which keeps the fields positive.")


SYMBOL_RE_TAU = Symbol(r"\mathrm{Re}_\tau", "friction Reynolds number, $u_\\tau \\delta / \\nu$, "
                       "of the friction velocity $u_\\tau$ and the channel's half height "
                       "$\\delta$", "TurbulentChannel:Re_τ")
SYMBOL_FORCE = Symbol(r"\mathbf{f}", "body force that drives the flow, in place of a pressure "
                      "drop along it", "IncompressibleCFD.forcing")
SYMBOL_CHANNEL_L = Symbol("L", "length of the channel, the period along $x$",
                          "TurbulentChannel:L")
SYMBOL_TURBULENT_STEP_RE = Symbol(r"\mathrm{Re}", "Reynolds number, $u_{\\mathrm{in}} H / \\nu$, "
                                  "of the inflow's velocity $u_{\\mathrm{in}} = 1$ and the "
                                  "step's height $H = 1$", "TurbulentBackwardStep:Re")
SYMBOL_UPSTREAM = Symbol(r"L_{\mathrm{u}}", "length of the channel ahead of the step",
                         "TurbulentBackwardStep:upstream")
SYMBOL_DOWNSTREAM = Symbol(r"L_{\mathrm{d}}", "length of the channel behind the step",
                           "TurbulentBackwardStep:downstream")
SYMBOL_STEP_SOLID = Symbol("B", "solid block below the channel ahead of the step, whose east "
                           "side is the step", "IncompressibleCFD.solids")
SYMBOL_INFLOW_TURBULENCE = Symbol(r"k_{\mathrm{in}}, \varepsilon_{\mathrm{in}}", "values of $k$ "
                                  "and $\\varepsilon$ that the inflow brings")
SYMBOL_TU = Symbol(r"\mathrm{Tu}", "turbulence intensity of the inflow",
                   "TurbulentBackwardStep:Tu")
SYMBOL_RATIO = Symbol(r"r_\nu", "ratio of the inflow's eddy viscosity to the fluid's viscosity",
                      "TurbulentBackwardStep:ratio")
#: The turbulent flows' viscous term and the text that brings it in.
_TURBULENT_STRESS = r"\nabla \cdot [2 (\nu + \nu_t)\, \mathbf{S}(\mathbf{u})]"
_TURBULENT = (" The flow is turbulent: $\\mathbf{u}$ and $p$ are its Reynolds averages, and the "
              "eddy viscosity $\\nu_t$ of a turbulence model joins the fluid's viscosity in the "
              "stress $2 (\\nu + \\nu_t) \\mathbf{S}$, as Boussinesq's hypothesis has it.")


def _type_model(o: Options) -> str:
    """The sentence that names the turbulence model a turbulent problem's type takes."""
    return (f" Its `model = {_model_type(o)}()` is {_MODEL_NAMES[o.viscosity]}, "
            "[eq:Turbulence model], whose eddy viscosity models the Reynolds stress but for its "
            "isotropic part" + _isotropic(o) + ", which $p$ takes up.")


def _isotropic(o: Options) -> str:
    """The isotropic part of the Reynolds stress, where the model carries k."""
    return "" if o.viscosity == "spalart_allmaras" else ", $\\frac{2}{3} k$"


def _turbulent_sections(o: Options) -> list[Section]:
    """The turbulent channel, in wall units, closed by a k-ε model, or Driver &
    Seegmiller's backward-facing step, closed by the k-ε model with wall functions."""
    head = (SYMBOL_U, SYMBOL_P, SYMBOL_T, SYMBOL_NU, SYMBOL_EDDY_VISCOSITY, SYMBOL_STRAIN)
    start_text, start, start_symbols = _turbulence_start(o, r"\min(L, 2)")
    if o.problem == "turbulent_channel":
        momentum = Section(
            "Mass and momentum",
            "An incompressible fluid flows between two parallel walls, through the rectangle "
            "$(0, L) \\times (0, 2)$, driven along $x$ by a pressure gradient, which the body "
            "force $\\mathbf{f}$ stands for. " + _FLOWS + _TURBULENT,
            (r"\nabla \cdot \mathbf{u} = 0", _MOMENTUM + _TURBULENT_STRESS + r" + \mathbf{f}",
             _STRAIN, r"\nu = \frac{1}{\mathrm{Re}_\tau}, \quad \mathbf{f} = (1, 0)"),
            (*head, SYMBOL_RE_TAU, SYMBOL_FORCE, SYMBOL_CHANNEL_L),
            "The equations are nondimensional, in the channel's half height $\\delta$ and the "
            "friction velocity $u_\\tau$: once the flow is steady, the force balances the shear "
            "stress on the walls, $\\tau_w = u_\\tau^2 = 1$. `TurbulentChannel()` is at "
            "$\\mathrm{Re}_\\tau = 1000$, as Lee & Moser's (2015) DNS is." + _type_model(o))
        initial = Section(
            "Initial condition",
            "The flow starts from the 1/7 power law across the channel, at the bulk velocity $U$ "
            "of the log law, the problem's velocity scale, as `TurbulentChannel` has it."
            + start_text,
            (r"\mathbf{u}(x, y, 0) = \left(\frac{8}{7}\, U (1 - |1 - y|)^{1/7}, 0\right)",
             r"U = \frac{\ln \mathrm{Re}_\tau}{0.41} + 5.2 - \frac{1}{0.41}", *start),
            tuple(start_symbols))
        conditions = Section(
            "Boundary conditions",
            "The walls at $y = 0$ and $y = 2$ are at rest, and the flow repeats along $x$ with "
            "the period $L$, as `TurbulentChannel` has it: the force $\\mathbf{f}$ drives it in "
            "place of a drop in pressure along it, which a periodic pressure cannot have.",
            (_NO_SLIP + "y = 0",
             r"\mathbf{u}(0, y, t) = \mathbf{u}(L, y, t), \quad p(0, y, t) = p(L, y, t)",
             _NO_SLIP + "y = 2"),
            (),
            "No side fixes the pressure, so it is determined only up to a constant, which the "
            "solver leaves out of its pressure equation.")
    else:
        momentum = Section(
            "Mass and momentum",
            "An incompressible fluid flows through a channel over a backward-facing step: the "
            "rectangle $(0, L_{\\mathrm{u}} + L_{\\mathrm{d}}) \\times (0, 9)$, less the step, "
            "a block of height 1 below the channel's first length $L_{\\mathrm{u}}$. " + _FLOWS
            + _TURBULENT,
            (r"\nabla \cdot \mathbf{u} = 0", _MOMENTUM + _TURBULENT_STRESS, _STRAIN,
             r"\nu = \frac{1}{\mathrm{Re}}"),
            (*head, SYMBOL_TURBULENT_STEP_RE, SYMBOL_UPSTREAM, SYMBOL_DOWNSTREAM),
            "The equations are nondimensional: the step's height $H$ is the unit of length, and "
            "the inflow's velocity that of velocity. `TurbulentBackwardStep()` is Driver & "
            "Seegmiller's (1985) step as NASA's Turbulence Modeling Resource poses it, at "
            "$\\mathrm{Re} = 34300$, with $L_{\\mathrm{u}} = 100$ and $L_{\\mathrm{d}} = 50$: "
            "the boundary layers that grow along the length ahead of the step make the Reynolds "
            "number of the centreline velocity 4 step heights ahead of it about the "
            "experiment's 36,000." + _type_model(o))
        initial = Section(
            "Initial condition",
            "The flow starts at the inflow's velocity above the step's top and at rest below "
            "it, and $k$ and $\\varepsilon$ at the inflow's values, as `TurbulentBackwardStep` "
            "has them: from the inflow's turbulence intensity $\\mathrm{Tu}$ and the ratio "
            "$r_\\nu$ of its eddy viscosity to the fluid's viscosity.",
            (r"\mathbf{u}(x, y, 0) = (1, 0) \quad \mathrm{for}\ y > 1, \qquad "
             r"\mathbf{u}(x, y, 0) = \mathbf{0} \quad \mathrm{for}\ y < 1",
             r"k(x, y, 0) = k_{\mathrm{in}}, \quad "
             r"\varepsilon(x, y, 0) = \varepsilon_{\mathrm{in}}",
             r"k_{\mathrm{in}} = \frac{3}{2} \mathrm{Tu}^2, \quad "
             r"\varepsilon_{\mathrm{in}} = \frac{C_\mu k_{\mathrm{in}}^2}{r_\nu \nu}"),
            (SYMBOL_INFLOW_TURBULENCE, SYMBOL_TU, SYMBOL_RATIO, SYMBOL_C_MU, SYMBOL_NU))
        conditions = Section(
            "Boundary conditions",
            "The flow enters through the west side above the step's top at the uniform velocity "
            "1, an `Inflow`, and leaves through an outflow on the east side. The channel's walls "
            "are at rest from the inflow on, so that its boundary layers grow along the length "
            "$L_{\\mathrm{u}}$ ahead of the step. The step is the east side of the block $B$ "
            "below that length, a `SolidBlock` whose sides are walls, as `solids(problem)` gives "
            "it. MAC2 takes it with the explicit time schemes only, as RK3CN solves for its "
            "viscous term, which the block's sides would change, and on uniform cells, on whose "
            "grid lines its edges lie.",
            (_NO_SLIP + "y = 0",
             r"\frac{\partial u}{\partial x} = 0, \quad \frac{\partial v}{\partial x} = 0, "
             r"\quad p = 0 \qquad \mathrm{at}\ x = L_{\mathrm{u}} + L_{\mathrm{d}}",
             _NO_SLIP + "y = 9",
             r"u = 1, \quad v = 0 \qquad \mathrm{at}\ x = 0,\ 1 < y < 9",
             _NO_SLIP.replace(r"\mathrm{at}", r"\mathrm{on}") + r"\partial B, \quad "
             r"B = (0, L_{\mathrm{u}}) \times (0, 1)"),
            (SYMBOL_STEP_SOLID,),
            "An outflow holds $p = 0$, which fixes the constant the pressure is otherwise free to "
            "take.")
    return [momentum, _turbulence_model(o), _near_wall(o), initial, conditions,
            _turbulence_boundary_conditions(o)]


def _cavity_sections(o: Options) -> list[Section]:
    """The cavity's balances and conditions, as the visitor sets its sides and scalars."""
    found = [_mass_and_momentum(o)]
    if o.turbulent:
        found.append(_turbulence_model(o))
        if _has_near_wall(o):
            found.append(_near_wall(o))
    if o.scalar:
        found.append(_scalar_transport(o))
    found += [_initial_condition(o), _boundary_conditions(o)]
    if o.turbulent:
        found.append(_turbulence_boundary_conditions(o))
    if o.scalar:
        found.append(_scalar_boundary_conditions(o))
    if o.lid:
        found.append(_lid_speed(o))
    return found


def sections(options: Options) -> list[Section]:
    """The equations of a setup, from the balances to the conditions on the sides."""
    o = normalise(options)
    found = (_cavity_sections(o) if o.problem == "cavity" else
             _step_sections(o) if o.problem == "step" else
             _turbulent_sections(o) if o.problem in TURBULENT_PROBLEMS else
             _phase_sections(o) if o.immiscible else
             _buoyant_sections(o))
    found.append(_discretization(o))
    if o.discretization == "mac2":
        found.append(_convection(o))
    found.append(_time_stepping(o))
    if o.phase and o.discretization == "mac2":
        found.append(_phase_stepping(o))
    if o.vof and o.discretization == "mac2":
        found.append(_vof_stepping(o))
    if o.level_set and o.discretization == "mac2":
        found.append(_level_set_stepping(o))
    if o.turbulent and o.discretization == "mac2":
        found.append(_turbulence_stepping(o))
    if (o.x_spacing, o.y_spacing) != ("uniform", "uniform"):
        found.append(_grid(o))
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


def symbol_table(options: Options, link: Callable[[str], str | None] | None = None) -> str:
    """The symbols as a Markdown table. With link, each Julia name links to the address link
    gives for its reference, where it gives one."""
    o = normalise(options)
    rows = ["| Symbol | Meaning | Julia | Used in |", "|---|---|---|---|"]
    where = used_in(o)
    for symbol in symbols(o):
        julia = f"`{julia_name(symbol.julia)}`" if symbol.julia else ""
        address = link(symbol.julia) if link and symbol.julia else None
        if address:
            julia = f"[{julia}]({address})"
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


def _problem_summary(o: Options) -> str:
    """The sentences that name one of the package's problems."""
    if o.problem == "step":
        return ("Gartling's (1990) backward-facing step: a parabolic inflow through the upper "
                "half of the west side passes a step of half the channel's height and leaves "
                "through an outflow on the east side."
                + (" An inlet channel ahead of the step, its floor a solid block, carries the "
                   "inflow to the step, as Erturk (2008) has it." if o.inlet else ""))
    if o.problem == "turbulent_channel":
        return ("A turbulent channel, as Lee & Moser's (2015) DNS has it: the fully developed "
                "flow between two walls at rest, periodic along $x$ and driven by a pressure "
                f"gradient, closed by {_CLOSURES[o.viscosity]}.")
    if o.problem == "turbulent_step":
        return ("Driver & Seegmiller's (1985) backward-facing step, as NASA's Turbulence "
                "Modeling Resource poses it: a turbulent inflow through the west side grows "
                "boundary layers along the channel's walls, passes a step and leaves through an "
                "outflow on the east side, closed by the k-ε model with wall functions.")
    if o.problem == "static_drop":
        return ("A static drop, told from the fluid around it by "
                + _told_by(o) + ": a circular drop "
                "at rest in a box " + ("periodic along $x$ and $y$" if o.periodic else
                                       "of no-slip walls")
                + (", ten times as dense and as viscous as the fluid around it"
                   if o.two_fluids else ", of the density and viscosity of the fluid around it")
                + ", which its surface tension holds at a higher pressure.")
    if o.problem == "capillary_wave":
        return ("A capillary wave, as Prosperetti (1981) solves it: the interface between two "
                "fluids of the same density and viscosity, told apart by a phase field, starts "
                "as a small wave between free-slip walls, periodic along $x$, and its surface "
                "tension makes it oscillate.")
    if o.problem == "rising_bubble":
        return ("Hysing et al.'s (2009) rising bubble: a bubble, told from the heavier fluid "
                "around it by " + _told_by(o)
                + ", rises under gravity in a box of no-slip floor and "
                "ceiling and free-slip sides, the fluids of densities and viscosities of their "
                "own.")
    if o.problem == "dam_break":
        return ("Martin & Moyce's (1952) dam break: a column of water, told from the air "
                "around it by " + _told_by(o) + ", collapses under gravity in a tank of no-slip "
                "walls.")
    if o.problem == "rayleigh_taylor":
        return ("A single-mode Rayleigh–Taylor instability: a heavier fluid "
                "over a lighter one, told apart by a phase field, its interface a small wave, "
                "between no-slip floor and ceiling and periodic along $x$, falls under gravity "
                "and rolls up.")
    ends = ("conduct heat, at a temperature linear between the hot wall and the cold one"
            if o.ends == "conducting" else "are insulated")
    if o.turbulent_convection:
        return ("A turbulent tall cavity, as Betts & Bokhari's (2000) experiment has it: its "
                f"west wall is hot and its east wall cold, its south and north walls {ends}, and "
                "the buoyancy of the temperature drives the flow, in free-fall units, closed by "
                f"{_MODEL_NAMES[o.viscosity]}.")
    if o.problem == "heated_cavity":
        return ("A differentially heated cavity, as de Vahl Davis (1983) has it: its west wall "
                f"is hot and its east wall cold, its south and north walls {ends}, and the "
                "buoyancy of the temperature drives the flow, in free-fall units.")
    return ("Rayleigh–Bénard convection " + ("in a layer periodic along $x$" if o.periodic else
                                             "in a box")
            + ": its south wall is hot and its north wall cold"
            + ("" if o.periodic else ", its east and west walls are insulated")
            + ", and the buoyancy of the temperature drives the flow, in free-fall units, from a "
            "perturbed conduction profile.")


def _told_by(o: Options) -> str:
    """What tells a problem's two fluids apart, in words."""
    return ("a phase field" if o.phase else "a volume fraction" if o.vof else
            "a conservative level set")


def summary(options: Options) -> str:
    """One sentence that names the setup."""
    o = normalise(options)
    numerical = (_grid_summary(o) + _DISCRETIZATION_SUMMARY[o.discretization]
                 + _CONVECTION_SUMMARY[o.convection] + _TIME_SCHEME_SUMMARY[o.time_scheme])
    if o.problem != "cavity":
        return _problem_summary(o) + numerical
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
    return (f"{head}, with {_and(phrases)}." + _VISCOSITY_SUMMARY.get(o.viscosity, "")
            + (" " + _scalar_summary(o) if o.scalar else "") + _density_summary(o) + numerical)


#: How the summary names the convection scheme, but the default.
_CONVECTION_SUMMARY = {"central": "", "blend": " A blend of central and upwind differences "
                       "convects it.", "van_leer": " The VanLeer limiter convects it.",
                       "koren": " The Koren limiter convects it.",
                       "minmod": " The Minmod limiter convects it.",
                       "superbee": " The Superbee limiter convects it.",
                       "mc": " The MC limiter convects it."}
#: How the summary names the time scheme, but the default.
_TIME_SCHEME_SUMMARY = {"euler": " Euler steps it in time.", "ab2": " AB2 steps it in time.",
                        "rk3": " RK3 steps it in time.", "rk3cn": ""}
#: How the summary names the discretization, but the default.
_DISCRETIZATION_SUMMARY = {"mac2": "", "mac4": " MAC4 discretizes it.",
                           "dgsem": " The DGSEM discretizes it."}


def _grid_summary(o: Options) -> str:
    """The sentence that names stretched cells, or nothing where they are uniform."""
    spacings = {d: getattr(o, f"{d}_spacing") for d in ("x", "y")}
    if set(spacings.values()) == {"uniform"}:
        return ""
    how = {"uniform": "uniform", "both": "clustered toward both sides",
           "mapped": "laid out by a map of one's own"}
    return " Its cells are " + _and([
        how.get(spacing, f"clustered toward the {spacing} side") + f" along ${d}$"
        for d, spacing in spacings.items()]) + "."


#: How the summary names a fluid whose density varies.
_DENSITY_SUMMARY = {
    "prescribed": " Its density is prescribed in space and time.",
    "scalar": " Its density is a function of the scalar, which carries it.",
}


def _density_summary(o: Options) -> str:
    """The sentence that names a density that varies: with two scalars, c's."""
    found = _DENSITY_SUMMARY.get(o.density, "")
    return found.replace("the scalar", "$c$") if _two(o) else found


#: How the summary names a fluid whose viscosity varies.
_VISCOSITY_SUMMARY = {
    "prescribed": " Its viscosity is prescribed in space and time.",
    "power_law": " The fluid follows a power law.",
    "bingham": " The fluid is a Bingham plastic.",
    "carreau": " The fluid is a Carreau fluid.",
}
#: How the summary names each turbulence model.
_CLOSURES = {"k_epsilon": "the k-ε model with wall functions",
             "launder_sharma": "Launder & Sharma's low-Reynolds-number k-ε model",
             "chien": "Chien's low-Reynolds-number k-ε model",
             "k_omega": "Wilcox's k-ω model", "sst": "Menter's k-ω SST model",
             "spalart_allmaras": "the Spalart–Allmaras model"}
_VISCOSITY_SUMMARY |= {model: f" The flow is turbulent, closed by {closure}."
                       for model, closure in _CLOSURES.items()}


def _scalar_summary(o: Options) -> str:
    """The sentences that name the scalars of a setup."""
    def set_by(name: str) -> str:
        by_kind = {kind: [side for side in SIDES if _scalar_condition(o, name, side) == kind]
                   for kind in ("dirichlet", "neumann")}
        how = {"dirichlet": "its value", "neumann": "its normal derivative"}
        found = [f"{how[kind]} on the {_and(sides)} side{'s' if len(sides) > 1 else ''}"
                 for kind, sides in by_kind.items() if sides]
        return ", set by " + " and by ".join(found) if found else ", periodic with the flow"

    extras = ["a source"] * o.source + ["an initial value of its own"] * o.initial
    with_extras = ", with " + _and(extras) if extras else ""
    if not _two(o):
        return ("It carries a scalar" + set_by("c") + with_extras + "."
                + (" The scalar pushes the flow by its buoyancy." if o.buoyancy else ""))
    buoyant = [name for name in _scalars(o) if _buoyant(o, name)]
    return ("It carries a scalar $c$" + set_by("c") + with_extras + ", and a second scalar $T$"
            + set_by("T") + "."
            + (" Both push the flow by their buoyancy." if len(buoyant) == 2 else
               f" ${buoyant[0]}$ pushes the flow by its buoyancy." if buoyant else ""))


def _fluid(o: Options) -> str:
    """The fluid as the assumptions name it: Newtonian where its viscosity is constant, as
    it is in a turbulent flow, whose eddy viscosity is the turbulence's, and with what of
    its density and viscosity stays constant. A buoyant scalar varies its density in the
    weight, and a density model throughout."""
    buoyant = o.buoyancy or o.second_scalar_buoyancy
    newtonian = o.viscosity == "constant" or o.turbulent
    constant = (["density"] * (o.density == "constant" and not buoyant)
                + ["viscosity"] * newtonian)
    return ("The fluid is incompressible" + (" and Newtonian" if newtonian else "")
            + (", with a constant " + " and ".join(constant) if constant else "") + ".")


#: What each density model takes for granted.
_DENSITY_ASSUMPTIONS = {
    "prescribed": ["The density varies in space and time, but not with the flow."],
    "scalar": ["The density follows the scalar at each point, at once."],
}
#: What each viscosity model takes for granted.
_VISCOSITY_ASSUMPTIONS = {
    "prescribed": ["The viscosity varies in space and time, but not with the flow."],
    "power_law": ["The fluid is generalized Newtonian: its viscosity follows the strain rate "
                  "at once, without memory or elasticity."],
    "bingham": ["The fluid is generalized Newtonian: its viscosity follows the strain rate "
                "at once, without memory or elasticity.",
                "The yield stress is regularized: where the fluid would not yield, it flows "
                "as a very viscous one."],
    "carreau": ["The fluid is generalized Newtonian: its viscosity follows the strain rate "
                "at once, without memory or elasticity."],
}
#: What a turbulence model takes for granted.
_REYNOLDS_AVERAGED = ["The equations are Reynolds-averaged: $\\mathbf{u}$ and $p$ are mean "
                      "values, and the turbulence acts on them through the Reynolds stress alone.",
                      "The Reynolds stress follows the mean rate of strain through an eddy "
                      "viscosity, the same in every direction: Boussinesq's hypothesis."]
_VISCOSITY_ASSUMPTIONS |= {
    "k_epsilon": _REYNOLDS_AVERAGED + ["The turbulence is fully developed, at high Reynolds "
                                       "numbers, as the standard k-ε model takes it."],
} | dict.fromkeys(LOW_RE_MODELS, _REYNOLDS_AVERAGED + [
    "The turbulence is fully developed away from the walls, and the model's damping functions "
    "carry it across the viscous sublayer next to them."]) | dict.fromkeys(K_OMEGA_MODELS, [
    *_REYNOLDS_AVERAGED, "The model holds across the viscous sublayer down to the walls, where "
    "$\\omega$ takes its value in the sublayer."]) | {"spalart_allmaras": [
    *_REYNOLDS_AVERAGED, "One transported field, $\\tilde{\\nu}$, carries the turbulence: "
    "its length scale follows from the distance to the nearest wall."]}
#: What the wall functions take for granted, where a turbulent flow has a no-slip wall.
_WALL_ASSUMPTION = ("Next to a no-slip wall the mean flow follows the log law, and the "
                    "turbulence is in equilibrium: its production balances its dissipation.")
#: What a low-Reynolds-number model takes for granted of its grid, where the flow has a
#: no-slip wall.
_RESOLVED_ASSUMPTION = ("The grid resolves the viscous sublayer at the no-slip walls: the "
                        "centres of the cells next to them lie at $y^+$ of about 1 or less.")


def _near_wall_assumption(o: Options) -> str:
    """What the turbulence model takes for granted next to a no-slip wall."""
    return _RESOLVED_ASSUMPTION if o.resolving else _WALL_ASSUMPTION


def _problem_assumptions(o: Options) -> list[str]:
    """What the equations of one of the package's problems take for granted."""
    if o.problem in TURBULENT_PROBLEMS:
        channel = o.problem == "turbulent_channel"
        return (["The fluid is incompressible and Newtonian, with a constant density and "
                 "viscosity.",
                 "The mean flow is two-dimensional, and no body force acts on it"
                 + (" but the force that stands for the pressure gradient." if channel else "."),
                 "The equations are nondimensional, and $p$ is the pressure divided by the "
                 "density."]
                + _VISCOSITY_ASSUMPTIONS[o.viscosity] + [_near_wall_assumption(o)]
                + (["No side fixes the pressure, which is determined only up to a constant.",
                    "The flow repeats along $x$ with the period $L$."] if channel else
                   ["The inflow is uniform, with turbulence of a given intensity and eddy "
                    "viscosity.",
                    "The outflow lies far enough downstream to leave the flow ahead of it "
                    "undisturbed."]))
    if o.immiscible:
        found = ["The fluids are incompressible, Newtonian and immiscible, "
                 + ("with the same constant density and viscosity." if not o.fluids else
                    "each with a constant density and viscosity of its own, linear in the "
                    "phase field across the interface." if o.phase else
                    "each with a constant density and viscosity of its own, the density linear "
                    "in the smoothed volume fraction and the viscosity harmonic in it."
                    if o.vof else
                    "each with a constant density and viscosity of its own, the density linear "
                    "in the level set and the viscosity harmonic in it."),
                 "The flow is two-dimensional, and no body force acts on it but the capillary "
                 "force" + (" and gravity." if o.problem in ("rising_bubble", "rayleigh_taylor",
                                                             "dam_break") else "."),
                 "The interface is diffuse, a width $\\varepsilon$ wide, and its surface tension "
                 "constant: the phase field obeys the Cahn–Hilliard equation, at a constant "
                 "mobility." if o.phase else
                 "The interface is sharp, a straight segment in each cell it crosses, and its "
                 "surface tension constant." if o.vof else
                 "The interface is a profile $\\varepsilon_\\psi$ wide, which a "
                 "reinitialization keeps, and its surface tension constant.",
                 "The equations are nondimensional.",
                 "No side fixes the pressure, which is determined only up to a constant."]
        if o.condition("east") == "periodic":
            found.append("The flow repeats along $x$" + (" and $y$" if o.periodic and
                                                         o.problem == "static_drop" else "")
                         + " with the period of the box.")
        return found
    if o.problem == "step":
        return ["The fluid is incompressible and Newtonian, with a constant density and "
                "viscosity.",
                "The flow is two-dimensional, and no body force acts on it.",
                "The equations are nondimensional, and $p$ is the pressure divided by the density.",
                "The inflow is fully developed: the parabola of a channel's flow.",
                "The outflow lies far enough downstream to leave the flow ahead of it undisturbed."]
    turbulent = o.turbulent_convection
    found = ["The fluid is incompressible and Newtonian, with a constant viscosity.",
             "The " + ("mean " if turbulent else "") + "flow is two-dimensional, and no body "
             "force acts on it but the buoyancy of the temperature.",
             "The equations are nondimensional, and $p$ is the pressure divided by the density.",
             "No side fixes the pressure, which is determined only up to a constant."]
    if turbulent:
        found += _VISCOSITY_ASSUMPTIONS[o.viscosity] + [
            _near_wall_assumption(o),
            "The turbulence carries heat as it carries momentum, at a constant turbulent "
            "Prandtl number."]
    if o.problem == "rayleigh_benard" and o.periodic:
        found.append("The flow repeats along $x$ with the period $L$.")
    return found + ["The density varies with the temperature, linearly and only in the weight: "
                    "the Boussinesq approximation.",
                    "The thermal diffusivity is constant."]


def assumptions(options: Options) -> list[str]:
    """What the equations of a setup take for granted."""
    o = normalise(options)
    if o.problem != "cavity":
        return _problem_assumptions(o)
    conditions = {o.condition(side) for side in SIDES}
    buoyant = [name for name in _scalars(o) if _buoyant(o, name)]
    pushing = ("the scalars" if len(buoyant) == 2 else f"${buoyant[0]}$" if _two(o) and buoyant
               else "the scalar")
    flow = "The mean flow" if o.turbulent else "The flow"
    found = [_fluid(o),
             f"{flow} is two-dimensional, and no body force acts on it." if not buoyant else
             "The flow is two-dimensional, and no body force acts on it but the buoyancy of "
             f"{pushing}.",
             "The equations are nondimensional, and $p$ is the pressure divided by the density."
             if o.density == "constant" else
             "The equations are nondimensional, and $p$ and $\\nu$ are divided by the "
             "reference density, to which $\\rho$ is relative."]
    found += _VISCOSITY_ASSUMPTIONS.get(o.viscosity, []) + [
        assumption.replace("the scalar", "$c$") if _two(o) else assumption
        for assumption in _DENSITY_ASSUMPTIONS.get(o.density, [])]
    if o.turbulent and _walls(o):
        found.append(_near_wall_assumption(o))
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
    if _two(o):
        passive = [name for name in _scalars(o) if not _buoyant(o, name)
                   and not (name == "c" and o.density == "scalar")]
        if buoyant:
            found.append(f"The density varies with {pushing}, linearly and only in the weight: "
                         "the Boussinesq approximation.")
        if len(passive) == 2:
            found.append("Both scalars are passive: they do not act on the flow.")
        elif passive:
            found.append(f"${passive[0]}$ is passive: it does not act on the flow.")
        found.append("The diffusivities of the scalars are constant.")
    elif o.scalar:
        if o.buoyancy:
            found.append("The density varies with the scalar, linearly and only in the "
                         "weight: the Boussinesq approximation.")
        elif o.density != "scalar":
            found.append("The scalar is passive: it does not act on the flow.")
        found.append("The diffusivity of the scalar is constant.")
    return found


# ── the LaTeX download ───────────────────────────────────────────────────────

_TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
                "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                "$": r"\$", "β": r"\ensuremath{\beta}",
                "γ": r"\ensuremath{\gamma}", "ε": r"\ensuremath{\varepsilon}",
                "κ": r"\ensuremath{\kappa}", "λ": r"\ensuremath{\lambda}", "μ": r"\ensuremath{\mu}", "ρ": r"\ensuremath{\rho}", "σ": r"\ensuremath{\sigma}",
                "τ": r"\ensuremath{\tau}", "ν": r"\ensuremath{\nu}",
                "ω": r"\ensuremath{\omega}", "á": r"\'{a}",
                # ν̃, ν with a combining tilde, as one character
                "\ue000": r"\ensuremath{\tilde{\nu}}"}


def _tex_escape(text: str) -> str:
    return "".join(_TEX_SPECIAL.get(char, char) for char in text.replace("ν̃", "\ue000"))


def _tex_code(text: str) -> str:
    """Code in typewriter type, which may break after a bracket, a dot or a comma."""
    return r"\texttt{" + re.sub(r"([(.,])", r"\1\\allowbreak{}", _tex_escape(text)) + "}"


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


# ── the PDF download ─────────────────────────────────────────────────────────
# The site cannot run LaTeX, so the browser builds the PDF with matplotlib, whose
# mathtext typesets the equations. matplotlib takes a while to install and import in the
# browser, so the site leaves it out (build_site.py), and it is installed and imported only
# when a PDF is asked for.


def matplotlib_installed() -> bool:
    """Whether matplotlib is there to import: on the site, not until a PDF is asked for."""
    return importlib.util.find_spec("matplotlib") is not None


def install_matplotlib() -> asyncio.Future:
    """Starts installing matplotlib in the browser, with Pyodide's micropip, which stlite
    installs the app's requirements with: a task of the page's event loop, done once
    matplotlib is in."""
    import micropip
    return asyncio.ensure_future(micropip.install("matplotlib"))

#: A4, and the margins, in points.
PAGE = (595.0, 842.0)
MARGIN = 57.0
TEXT_WIDTH = PAGE[0] - 2 * MARGIN
#: The size of each kind of type, in points.
_SIZES = {"title": 18.0, "heading": 13.0, "text": 10.0, "equation": 11.0, "table": 8.5}
#: The columns of the symbol table: Symbol, Meaning, Julia, Used in, in points.
_COLUMNS = (70.0, 190.0, 160.0, TEXT_WIDTH - 420.0)
#: Room kept at the right of an equation for its number.
_NUMBER_ROOM = 40.0
#: Text and math in STIX, which match; code in DejaVu Sans Mono. All ship with matplotlib.
_STYLE = {"mathtext.fontset": "stix", "font.family": "serif", "font.serif": ["STIXGeneral"],
          "font.monospace": ["DejaVu Sans Mono"], "pdf.fonttype": 42, "text.hinting": "none"}
#: The resolution text is measured at: the PDF has no pixels, so widths rounded to the
#: pixels of a coarse one would set words too close or too far apart.
_MEASURE_DPI = 720


def _words(markdown: str) -> list[list[tuple[str, str]]]:
    """Text with `code` and $math$ as words to set, each a run of pieces with no space
    between them, a piece being its text and its font family."""
    words, word = [], []
    for n, part in enumerate(markdown.split("`")):
        if n % 2:
            word.append((part, "monospace"))
            continue
        for piece in re.findall(r"\$[^$]*\$|\s+|[^\s$]+", part):
            if piece.isspace():
                if word:
                    words.append(word)
                word = []
            else:
                word.append((piece, "serif"))
    if word:
        words.append(word)
    return words


def _chunks(word: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    """A word cut after each bracket or dot of its code, where the LaTeX lets code break."""
    chunks, chunk = [], []
    for text, family in word:
        cuts = re.findall(r"[^(.]*[(.]|[^(.]+", text) if family == "monospace" else [text]
        for cut in cuts:
            chunk.append((cut, family))
            if family == "monospace" and cut[-1] in "(.":
                chunks.append(chunk)
                chunk = []
    return chunks + ([chunk] if chunk else [])


class _Layout:
    """Sets text on A4 pages from the top down, and starts a page when one fills.

    overfull collects what does not fit the width it is given."""

    def __init__(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        self._figure = Figure
        self._measured = Figure(figsize=(PAGE[0] / 72, PAGE[1] / 72), dpi=_MEASURE_DPI)
        self._renderer = FigureCanvasAgg(self._measured).get_renderer()
        self._sizes: dict = {}
        self.pages: list = []
        self.overfull: list[str] = []
        self.new_page()

    def new_page(self) -> None:
        self.page = self._figure(figsize=(PAGE[0] / 72, PAGE[1] / 72), dpi=72)
        self.pages.append(self.page)
        self.y = PAGE[1] - MARGIN

    def room(self, height: float) -> None:
        """Start a new page unless height fits on this one."""
        if self.y - height < MARGIN and self.y < PAGE[1] - MARGIN:
            self.new_page()

    def _box(self, text: str, size: float, family: str, weight: str):
        found = self._measured.text(0, 0, text, size=size, family=family, weight=weight)
        box = found.get_window_extent(self._renderer)
        found.remove()
        return box

    def measure(self, text: str, size: float, family: str = "serif",
                weight: str = "normal") -> tuple[float, float]:
        """The width text advances by and its height, in points.

        A box holds the ink alone, so the width is taken between two stems, which
        keeps the side bearings and the spaces at the ends."""
        key = (text, size, family, weight)
        if key not in self._sizes:
            points = 72 / _MEASURE_DPI
            stems = self._box("II", size, family, weight).width
            width = (self._box(f"I{text}I", size, family, weight).width - stems) * points
            self._sizes[key] = (width, self._box(text, size, family, weight).height * points)
        return self._sizes[key]

    def put(self, x: float, y: float, text: str, size: float, **style) -> None:
        self.page.text(x / PAGE[0], y / PAGE[1], text, size=size, **style)

    def rule(self, y: float, x0: float = MARGIN, x1: float = PAGE[0] - MARGIN,
             width: float = 0.6) -> None:
        from matplotlib.lines import Line2D

        self.page.add_artist(Line2D([x0 / PAGE[0], x1 / PAGE[0]], [y / PAGE[1]] * 2,
                                    linewidth=width, color="black",
                                    transform=self.page.transFigure))

    def _piece_size(self, piece: tuple[str, str], size: float) -> tuple[float, float]:
        text, family = piece
        return self.measure(text, size * (0.92 if family == "monospace" else 1.0), family)

    def _wide(self, word: list[tuple[str, str]], size: float) -> float:
        return sum(self._piece_size(piece, size)[0] for piece in word)

    def _parts(self, word: list[tuple[str, str]], width: float,
               size: float) -> list[list[tuple[str, str]]]:
        """A word, or if it is too wide for the width, the parts it breaks into after
        brackets and dots of its code, each as wide as fits."""
        if self._wide(word, size) <= width:
            return [word]
        parts, part = [], []
        for chunk in _chunks(word):
            if part and self._wide(part + chunk, size) > width:
                parts.append(part)
                part = []
            part = part + chunk
        return parts + [part]

    def lines(self, markdown: str, width: float, size: float) -> list[list[list[tuple[str, str]]]]:
        """The words of markdown, filled into lines of the width given. Code too wide for
        them breaks after a bracket or a dot, as the LaTeX lets it."""
        space = self.measure(" ", size)[0]
        lines, line, used = [], [], 0.0
        for word in _words(markdown):
            for part in self._parts(word, width, size):
                wide = self._wide(part, size)
                if wide > width:
                    self.overfull.append("".join(text for text, _ in part))
                if line and used + space + wide > width:
                    lines.append(line)
                    line, used = [], 0.0
                used += (space if line else 0.0) + wide
                line.append(part)
        return lines + ([line] if line else [])

    def line_height(self, line, size: float) -> float:
        tallest = max((self._piece_size(piece, size)[1] for word in line for piece in word),
                      default=0.0)
        return max(size * 1.4, tallest * 1.2)

    def set_line(self, x: float, baseline: float, line, size: float) -> None:
        space = self.measure(" ", size)[0]
        for word in line:
            for piece in word:
                text, family = piece
                self.put(x, baseline, text, size * (0.92 if family == "monospace" else 1.0),
                         family=family, va="baseline")
                x += self._piece_size(piece, size)[0]
            x += space

    def paragraph(self, markdown: str, size: float = _SIZES["text"], indent: float = 0.0,
                  bullet: bool = False) -> None:
        for n, line in enumerate(self.lines(markdown, TEXT_WIDTH - indent, size)):
            height = self.line_height(line, size)
            self.room(height)
            baseline = self.y - 0.75 * height
            if bullet and n == 0:
                self.put(MARGIN + indent - 10.0, baseline, "•", size, va="baseline")
            self.set_line(MARGIN + indent, baseline, line, size)
            self.y -= height
        self.y -= 0.5 * size

    def opening_height(self, section: Section) -> float:
        """The height of a section's heading, text and first equation, which a page
        keeps together."""
        size = _SIZES["text"]
        text = sum(self.line_height(line, size)
                   for line in self.lines(section.text, TEXT_WIDTH, size)) if section.text else 0.0
        first = section.equations[0].replace(r"\frac", r"\dfrac")
        return (3.6 * _SIZES["heading"] + text + 0.5 * size
                + self.measure(f"${first}$", _SIZES["equation"])[1] + 12.0)

    def heading(self, text: str, size: float = _SIZES["heading"]) -> None:
        self.room(4.0 * size)
        self.y -= 0.8 * size
        self.put(MARGIN, self.y - size, text, size, weight="bold", va="baseline")
        self.y -= 1.9 * size

    def equation(self, tex: str, number: int) -> None:
        size = _SIZES["equation"]
        # mathtext sets a fraction in text style, where LaTeX displays it
        tex = tex.replace(r"\frac", r"\dfrac")
        width, height = self.measure(f"${tex}$", size)
        if width > TEXT_WIDTH - 2 * _NUMBER_ROOM:
            self.overfull.append(tex)
        height += 12.0
        self.room(height)
        middle = self.y - 0.5 * height
        self.put(PAGE[0] / 2, middle, f"${tex}$", size, ha="center", va="center")
        self.put(PAGE[0] - MARGIN, middle, f"({number})", size, ha="right", va="center")
        self.y -= height

    def table(self, rows: list[tuple[str, str, str, str]]) -> None:
        """A table under a header row, its cells as Markdown that wraps in its column."""
        size = _SIZES["table"]
        header = ("Symbol", "Meaning", "Julia", "Used in")
        for n, row in enumerate([header, *rows]):
            cells = [self.lines(cell, width - 6.0, size) for cell, width in zip(row, _COLUMNS)]
            heights = [sum(self.line_height(line, size) for line in cell) for cell in cells]
            height = max(heights) + 3.0
            self.room(height + (4.0 if n == 0 else 0.0))
            if n == 0:
                self.rule(self.y, width=1.0)
            x = MARGIN
            for cell, width in zip(cells, _COLUMNS):
                y = self.y - 1.5
                for line in cell:
                    line_height = self.line_height(line, size)
                    self.set_line(x, y - 0.75 * line_height, line, size)
                    y -= line_height
                x += width
            self.y -= height
            if n == 0:
                self.rule(self.y)
        self.rule(self.y, width=1.0)
        self.y -= _SIZES["text"]


def _symbol_rows(options: Options) -> list[tuple[str, str, str, str]]:
    where = used_in(options)
    return [(f"${symbol.tex}$", symbol.meaning,
             f"`{julia_name(symbol.julia)}`" if symbol.julia else "",
             numbers_text(where[symbol.tex])) for symbol in symbols(options)]


def _pdf(summary_text: str, assumption_texts: list[str],
         sections_numbered: list[tuple[Section, list[int]]],
         rows: list[tuple[str, str, str, str]]) -> tuple[bytes, list[str]]:
    """A PDF of the parts given, with what did not fit the width of its page."""
    import matplotlib
    from matplotlib.backends.backend_pdf import PdfPages

    # fontTools reports each font it subsets, which the browser's console shows
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    with matplotlib.rc_context(_STYLE):
        layout = _Layout()
        layout.y -= _SIZES["title"]
        layout.put(PAGE[0] / 2, layout.y, "Model equations", _SIZES["title"], ha="center",
                   va="baseline")
        layout.y -= 2.0 * _SIZES["title"]
        layout.paragraph(summary_text)
        layout.heading("Assumptions")
        for text in assumption_texts:
            layout.paragraph(text, indent=14.0, bullet=True)
        for section, numbers in sections_numbered:
            layout.room(layout.opening_height(section))
            layout.heading(section.title)
            if section.text:
                layout.paragraph(section.text)
            for equation, number in zip(section.equations, numbers):
                layout.equation(equation, number)
            if section.after:
                layout.paragraph(section.after)
        # The heading, the header row and a first row on the same page
        layout.room(3.6 * _SIZES["heading"] + 6.0 * 1.4 * _SIZES["table"])
        layout.heading("Symbols")
        layout.table(rows)
        for number, page in enumerate(layout.pages, 1):
            page.text(0.5, MARGIN / 2 / PAGE[1], str(number), size=_SIZES["text"], ha="center")
        out = io.BytesIO()
        # Without a creation date, the same setup gives the same file
        with PdfPages(out, metadata={"Title": "Model equations", "CreationDate": None}) as pdf:
            for page in layout.pages:
                pdf.savefig(page)
    return out.getvalue(), layout.overfull


def pdf_document(options: Options) -> bytes:
    """The equations of a setup as a PDF, as the LaTeX document has them."""
    o = normalise(options)
    document, _ = _pdf(summary(o), assumptions(o), numbered(o), _symbol_rows(o))
    return document
