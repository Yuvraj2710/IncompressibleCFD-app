"""The model equations, checked without Streamlit.

model_equations.py turns a flow setup into its equations and a symbol table. These
tests go through every setup the page offers: the equations are well formed, each side
gets its condition, and each symbol names its Julia reference in a form the package's
names can be checked against.
"""

import asyncio
import json
import re
import shutil
import subprocess
import sys
import types
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import model_equations as me


@lru_cache(maxsize=None)
def setups():
    """Every setup of the cavity of a constant viscosity and density, on uniform cells, with
    one scalar at most. A viscosity or density model changes only the mass and momentum
    balance (test_a_model_of_the_fluid_changes_only_the_momentum_balance), and stretched
    cells only add the grid (test_stretched_cells_only_add_the_grid), so the tests check
    them on model_setups(), a second scalar on second_scalar_setups(), a turbulence model on
    turbulence_setups(), and the package's problems on problem_setups()."""
    return tuple(me.all_options(problem="cavity", viscosity="constant", density="constant",
                                second_scalar=False,
                                discretization="mac2", convection="central", time_scheme="rk3cn",
                                x_spacing="uniform", y_spacing="uniform"))


#: The models of a viscosity that varies with space and time or the strain rate, which
#: change only the momentum balance: the turbulence models add equations of their own.
MODELS = [name for name in me.VISCOSITIES if name not in ("constant", *me.TURBULENCE_MODELS)]
DENSITY_MODELS = [name for name in me.DENSITIES if name != "constant"]


@lru_cache(maxsize=None)
def model_setups():
    """Each viscosity model in a cavity, in a rectangle without a lid, and with a buoyant
    scalar that has a source; each density model with a scalar, with and without each
    viscosity model, and in a rectangle without a lid; each pair of spacings, and a
    one-sided clustering across periodic sides along each direction."""
    viscous = [replace(options, viscosity=model) for model in MODELS
               for options in (me.Options(), me.Options(north="no_slip"),
                               me.Options(scalar=True, buoyancy=True, source=True))]
    dense = [replace(me.Options(scalar=True, north="no_slip"), viscosity=viscosity,
                     density=density) for density in DENSITY_MODELS
             for viscosity in ("constant", *MODELS)]
    grids = [me.Options(x_spacing=x, y_spacing=y) for x in me.SPACINGS["x"]
             for y in me.SPACINGS["y"] if (x, y) != ("uniform", "uniform")]
    grids += [me.Options(east="periodic", west="periodic", x_spacing="east"),
              me.Options(south="periodic", north="periodic", y_spacing="south",
                         x_spacing="both")]
    # Each discretization alone, with a scalar, beside periodic sides, and beyond itself
    discretized = [me.Options(discretization=name, **changes)
                   for name in ("mac4", "dgsem")
                   for changes in ({}, {"scalar": True, "buoyancy": True, "source": True},
                                   {"east": "periodic", "north": "free_slip"},
                                   {"viscosity": "bingham", "density": "prescribed",
                                    "x_spacing": "both"})]
    # Each time scheme, with a variable viscosity and density, and on the DGSEM
    stepped = [me.Options(time_scheme=scheme, **changes) for scheme in me.TIME_SCHEMES
               for changes in ({}, {"scalar": True, "viscosity": "power_law", "density": "scalar"},
                               {"discretization": "dgsem"})]
    # Each convection scheme, with a scalar and on stretched cells, and beyond MAC4 and the DGSEM
    convected = [me.Options(convection=scheme, **changes) for scheme in me.CONVECTIONS
                 for changes in ({}, {"scalar": True, "x_spacing": "both"},
                                 {"discretization": "mac4"}, {"discretization": "dgsem"})]
    return tuple(me.normalise(options)
                 for options in viscous + dense + grids + discretized + stepped + convected)


#: A flow of each kind of periodic sides, which the scalars take on.
PERIODIC = ({}, {"east": "periodic", "west": "periodic"},
            {"south": "periodic", "north": "periodic"}, dict.fromkeys(me.SIDES, "periodic"))


@lru_cache(maxsize=None)
def second_scalar_setups():
    """A second scalar beside the first in a flow of each kind of periodic sides: with the
    first's source and initial value, all Neumann with buoyancy, mixed with the first's
    buoyancy, and with both buoyancies; and beside a first that a density model reads.
    julia/write_scripts.py takes them as candidates."""
    seconds = ({"source": True, "initial": True},
               {f"second_scalar_{side}": "neumann" for side in me.SIDES}
               | {"second_scalar_buoyancy": True},
               {"second_scalar_east": "neumann", "second_scalar_west": "neumann", "buoyancy": True},
               {"buoyancy": True, "second_scalar_buoyancy": True})
    found = [me.Options(scalar=True, second_scalar=True, **flow, **second)
             for flow in PERIODIC for second in seconds]
    found += [me.Options(scalar=True, second_scalar=True, density=model)
              for model in DENSITY_MODELS]
    return tuple(me.normalise(options) for options in found)


#: Flows of each kind of side that a turbulence model closes: the cavity, with its lid
#: ramped, the cavity with an outflow, a layer over a moving wall under a free-slip one, and
#: a box periodic both ways, which has no wall. An inflow takes no k-ε model.
TURBULENT_FLOWS = ({}, {"ramp": True}, {"east": "outflow"},
                   {"south": "moving", "east": "periodic", "north": "free_slip",
                    "west": "periodic"},
                   dict.fromkeys(me.SIDES, "periodic"))
#: The flows with an inflow, which the models that resolve the viscous sublayer alone take,
#: SST aside
RESOLVING_INFLOWS = ({"east": "outflow", "north": "no_slip", "west": "inflow"}, {"west": "inflow"})


@lru_cache(maxsize=None)
def turbulence_setups():
    """The k-ε model in each of TURBULENT_FLOWS, with each time scheme, with a TVD limiter on
    stretched cells, and beyond MAC4 and the DGSEM, and the low-Reynolds-number models in
    each of TURBULENT_FLOWS and RESOLVING_INFLOWS and with each time scheme.
    julia/write_scripts.py takes them as candidates."""
    found = [me.Options(viscosity="k_epsilon", **flow) for flow in TURBULENT_FLOWS]
    found += [me.Options(viscosity="k_epsilon", time_scheme=scheme, **flow)
              for scheme in me.TIME_SCHEMES for flow in TURBULENT_FLOWS[:3]]
    found += [me.Options(viscosity="k_epsilon", convection="van_leer", x_spacing="both",
                         y_spacing="south")]
    found += [me.Options(viscosity="k_epsilon", discretization=name)
              for name in ("mac4", "dgsem")]
    found += [me.Options(viscosity=model, **flow) for model in me.RESOLVING_MODELS
              for flow in TURBULENT_FLOWS + RESOLVING_INFLOWS
              if model != "sst" or flow not in RESOLVING_INFLOWS]
    found += [me.Options(viscosity=model, time_scheme=scheme) for model in me.RESOLVING_MODELS
              for scheme in me.TIME_SCHEMES]
    return tuple(dict.fromkeys(me.normalise(options) for options in found))


#: Each of the package's problems, in each of its variants, and the turbulent channel with
#: each turbulence model.
PROBLEM_VARIANTS = ({"problem": "step"}, {"problem": "step", "inlet": True},
                    {"problem": "heated_cavity"}, {"problem": "rayleigh_benard"},
                    {"problem": "rayleigh_benard", "periodic": True},
                    {"problem": "turbulent_channel"}, {"problem": "turbulent_step"},
                    *({"problem": "turbulent_channel", "viscosity": model}
                      for model in me.RESOLVING_MODELS),
                    {"problem": "heated_cavity", "ends": "conducting"},
                    *({"problem": "heated_cavity", "viscosity": model, "ends": ends}
                      for model in me.RESOLVING_MODELS for ends in me.ENDS),
                    *({"problem": "static_drop", "periodic": periodic, "two_fluids": two,
                       "interface": interface}
                      for periodic in (False, True) for two in (False, True)
                      for interface in me.INTERFACES),
                    *({"problem": problem} for problem in me.PHASE_PROBLEMS[1:]),
                    {"problem": "rising_bubble", "interface": "vof"},
                    {"problem": "rising_bubble", "interface": "level_set"},
                    {"problem": "dam_break", "interface": "level_set"})


@lru_cache(maxsize=None)
def problem_setups():
    """Each of the package's problems on each discretization, and on stretched cells, and
    those of a phase field with each time scheme.
    julia/write_scripts.py takes them as candidates."""
    found = [me.Options(discretization=name, **variant) for variant in PROBLEM_VARIANTS
             for name in me.DISCRETIZATIONS]
    found += [me.Options(x_spacing="both", y_spacing="mapped", **variant)
              for variant in PROBLEM_VARIANTS]
    found += [me.Options(problem=problem, time_scheme=scheme) for problem in me.PHASE_PROBLEMS
              for scheme in me.TIME_SCHEMES]
    found += [me.Options(problem=problem, interface=interface, time_scheme=scheme)
              for problem in ("static_drop", "rising_bubble") for interface in ("vof", "level_set")
              for scheme in me.TIME_SCHEMES]
    return tuple(me.normalise(options) for options in found)


@lru_cache(maxsize=None)
def covering():
    """Every flow setup without a scalar and, with one, its sides all Dirichlet with a
    source and an initial value, all Neumann with buoyancy, mixed, and all Dirichlet with a
    source and buoyancy, and those of model_setups(), second_scalar_setups(),
    turbulence_setups() and problem_setups(): every equation, text and symbol of the setups,
    in a twentieth of them (test_the_covering_setups_have_every_part)."""
    found = {}
    for options in setups():
        if not options.scalar:
            found[options] = None
            mixed = {f"scalar_{side}": "neumann" for side in ("east", "west")}
            for scalar in ({"source": True, "initial": True},
                           {f"scalar_{side}": "neumann" for side in me.SIDES} | {"buoyancy": True},
                           mixed, {"source": True, "buoyancy": True}):
                found[me.normalise(replace(options, scalar=True, **scalar))] = None
    return (tuple(found) + model_setups() + second_scalar_setups() + turbulence_setups()
            + problem_setups())


def cavities():
    """The covering setups of the cavity, whose sides and fluid the visitor sets."""
    return tuple(options for options in covering() if options.problem == "cavity")


@lru_cache(maxsize=None)
def sections_by_problem():
    """The distinct sections of the setups of each problem."""
    found: dict = {}
    for options in (setups() + model_setups() + second_scalar_setups() + turbulence_setups()
                    + problem_setups()):
        found.setdefault(options.problem, {}).update(dict.fromkeys(me.sections(options)))
    return {problem: tuple(sections) for problem, sections in found.items()}


@lru_cache(maxsize=None)
def distinct_sections():
    return tuple(dict.fromkeys(section for sections in sections_by_problem().values()
                               for section in sections))


def distinct_symbols():
    return tuple(dict.fromkeys(symbol for section in distinct_sections()
                               for symbol in section.symbols))


def balanced(tex):
    """Whether the braces of tex pair up, and its \\left with \\right."""
    depth = 0
    for brace in re.findall(r"\\[{}]|[{}]", tex):
        if brace in "{}":
            depth += 1 if brace == "{" else -1
            if depth < 0:
                return False
    return depth == 0 and tex.count(r"\left") == tex.count(r"\right")


def inline_math(text):
    """The $...$ pieces of a text, which has to pair its dollars and its backticks."""
    assert text.count("$") % 2 == 0, text
    assert text.count("`") % 2 == 0, text
    return text.split("$")[1::2]


def section(options, title):
    return next(found for found in me.sections(options) if found.title == title)


# ── the choices ──────────────────────────────────────────────────────────────

def test_every_setup_is_distinct_and_normalised():
    found = setups()
    assert len(set(found)) == len(found)
    assert all(me.normalise(options) == options for options in found)
    for side in me.SIDES:
        assert {options.condition(side) for options in found} == set(me.CONDITIONS)


def test_the_setups_are_every_pairing_of_the_sides_with_or_without_a_scalar():
    # A pair of opposite sides is periodic together, or each side is one of the other
    # five conditions. A moving north wall is the lid, with or without a ramp: 30
    # south-north pairs that are not periodic, and 25 east-west ones.
    flows = (30 + 1) * (25 + 1)
    assert sum(not options.scalar for options in setups()) == flows

    # A scalar is Dirichlet or Neumann on each side that is not periodic, with or
    # without a source, an initial value and buoyancy
    def scalars(not_periodic):
        return 8 * 2 ** not_periodic
    with_scalar = (30 * 25 * scalars(4) + 30 * scalars(2) + 25 * scalars(2) + scalars(0))
    assert len(setups()) == flows + with_scalar == 98574
    # and each with any of the viscosities but a turbulence model, and a density that is
    # constant, prescribed, or, with a scalar that does not push the flow, a function of it;
    # or, without a scalar, with a turbulence model, of constant density: k-ε and SST without
    # an inflow, 20 south-north pairs that are not periodic and 16 east-west ones, and the
    # other models that resolve the viscous sublayer with any
    buoyant = sum(options.buoyancy for options in setups())
    densities = 2 * flows + 3 * (with_scalar - buoyant) + buoyant
    on_uniform_cells = me.all_options(problem="cavity", x_spacing="uniform", y_spacing="uniform",
                                      discretization="mac2", convection="central",
                                      time_scheme="rk3cn", second_scalar=False)
    laminar = len(me.VISCOSITIES) - len(me.TURBULENCE_MODELS)
    turbulent = 2 * (20 + 1) * (16 + 1) + (len(me.RESOLVING_MODELS) - 1) * flows
    assert sum(1 for _ in on_uniform_cells) == laminar * densities + turbulent
    # by each discretization
    # and on any of the five spacings along each direction, whatever the rest
    for options in model_setups():
        assert me.choices("x_spacing", options) == me.SPACINGS["x"]
        assert me.choices("y_spacing", options) == me.SPACINGS["y"]
        assert me.choices("discretization", options) == me.DISCRETIZATIONS
        assert me.choices("time_scheme", options) == me.TIME_SCHEMES
        assert me.choices("convection", options) == me.CONVECTIONS


def test_all_options_fixes_the_options_it_is_given_where_they_apply():
    fixed = list(me.all_options(problem="cavity", south="periodic", east="periodic", scalar=False,
                                viscosity="constant", density="constant",
                                discretization="mac2", convection="central", time_scheme="rk3cn",
                                x_spacing="uniform", y_spacing="uniform"))
    assert fixed == [me.Options(south="periodic", east="periodic", north="periodic",
                                west="periodic")]
    # An option fixed where it does not apply keeps its default; a value ruled out, none
    assert list(me.all_options(problem="cavity", north="free_slip", ramp=True, scalar=False,
                               viscosity="constant", density="constant",
                               discretization="mac2", convection="central", time_scheme="rk3cn",
                               x_spacing="uniform", y_spacing="uniform", south="no_slip",
                               east="no_slip", west="no_slip")) == [
        me.Options(north="free_slip")]
    assert list(me.all_options(problem="cavity", density="scalar", scalar=False)) == []


def test_periodic_sides_come_in_opposite_pairs():
    for options in setups():
        for side, opposite in me.OPPOSITE.items():
            assert (options.condition(side) == "periodic") == (
                options.condition(opposite) == "periodic")


@pytest.mark.parametrize("given, expected", [
    (dict(south="periodic"), dict(north="periodic", ramp=False)),
    (dict(east="periodic", west="outflow"), dict(west="periodic")),
    (dict(north="periodic"), dict(north="no_slip")),
    (dict(west="periodic"), dict(west="no_slip")),
    (dict(north="free_slip", ramp=True), dict(ramp=False)),
    (dict(north="moving", ramp=True), dict(ramp=True)),
])
def test_a_choice_that_does_not_apply_goes_back_to_one_that_does(given, expected):
    options = me.normalise(me.Options(**given))
    assert {name: getattr(options, name) for name in expected} == expected


def test_an_unknown_option_is_refused():
    with pytest.raises(ValueError, match="speed"):
        me.choices("speed", me.Options())


def test_only_the_default_sides_are_the_cavity_walls():
    assert me.Options().cavity_walls
    assert me.Options(ramp=True).cavity_walls
    assert sum(options.cavity_walls for options in setups() if not options.scalar) == 2


# ── the address ──────────────────────────────────────────────────────────────

def test_every_setup_comes_back_from_its_address():
    for options in setups():
        assert me.normalise(me.Options(**me.from_query(me.to_query(options)))) == options


@pytest.mark.parametrize("model", MODELS)
def test_a_viscosity_model_comes_back_from_its_address(model):
    options = me.Options(viscosity=model, scalar=True)
    assert me.to_query(options) == {"viscosity": model, "scalar": "yes"}
    assert me.normalise(me.Options(**me.from_query(me.to_query(options)))) == options


def test_every_setup_comes_back_from_its_file():
    for options in setups() + model_setups():
        assert me.from_config(me.to_config(options)) == options


def test_a_setup_file_names_every_choice():
    found = json.loads(me.to_config(me.Options(east="outflow", west="inflow")))
    assert found["kind"] == me.CONFIG_KIND and found["version"] == me.CONFIG_VERSION
    assert list(found["setup"]) == list(me.OPTION_NAMES)
    assert found["setup"]["east"] == "outflow" and found["setup"]["ramp"] is False
    # A choice that does not apply is written at its default
    assert json.loads(me.to_config(me.Options(north="free_slip", ramp=True)))["setup"]["ramp"] \
        is False


def test_a_setup_file_reads_as_bytes_and_with_choices_left_out():
    text = json.dumps({"kind": me.CONFIG_KIND, "version": 1,
                       "setup": {"north": "free_slip", "ramp": True, "scalar": True}})
    assert me.from_config(text.encode()) == me.Options(north="free_slip", scalar=True)
    # A choice the others rule out falls back as the sidebar has it
    periodic = json.dumps({"kind": me.CONFIG_KIND, "version": 1,
                           "setup": {"south": "periodic", "north": "no_slip"}})
    assert me.from_config(periodic) == me.normalise(me.Options(south="periodic"))


def config(**changes):
    found = {"kind": me.CONFIG_KIND, "version": 1, "setup": {}}
    found.update(changes)
    return json.dumps(found)


@pytest.mark.parametrize("text, message", [
    ("{not json", "The file is not JSON"),
    ("[1, 2]", "The file is not a setup file"),
    (json.dumps({"version": 1, "setup": {}}), "The file is not a setup file"),
    (config(version=2), "version 2"),
    (config(setup=[]), 'no "setup"'),
    (config(setup={"colour": "blue"}), "no choice called 'colour'"),
    (config(setup={"ramp": "yes"}), "'ramp' is true or false"),
    (config(setup={"east": "lid"}), "'east' is one of 'no_slip'"),
    (config(setup={"east": ["outflow"]}), "'east' is one of"),
    (b"\xff\xfe", "The file is not JSON"),
])
def test_a_file_that_is_not_a_setup_says_what_is_wrong(text, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        me.from_config(text)


def test_the_default_setup_has_an_address_without_a_query():
    assert me.to_query(me.Options()) == {}


def test_an_address_names_only_the_choices_that_differ_from_the_defaults():
    assert me.to_query(me.Options(west="inflow", east="outflow")) == {
        "east": "outflow", "west": "inflow"}
    assert me.to_query(me.Options(ramp=True)) == {"ramp": "yes"}


def test_an_address_with_unknown_names_or_values_opens_what_it_can():
    query = {"south": "free_slip", "north": "lid", "ramp": "maybe", "colour": "blue"}
    assert me.from_query(query) == {"south": "free_slip"}


def test_each_example_is_a_distinct_setup_the_page_offers():
    examples = list(me.EXAMPLES.values())
    assert len(set(examples)) == len(examples)
    assert all(me.normalise(options) == options for options in examples)


# ── the equations ────────────────────────────────────────────────────────────

def test_the_equations_are_well_formed():
    for found in distinct_sections():
        assert found.equations, found.title
        for equation in found.equations:
            assert balanced(equation), equation
        for text in (found.text, found.after):
            assert "[eq:" not in text, text
            for piece in inline_math(text):
                assert balanced(piece), piece
    for symbol in distinct_symbols():
        assert balanced(symbol.tex), symbol.tex
        for piece in inline_math(symbol.meaning):
            assert balanced(piece), piece


def model_keyword(reference):
    """The keyword of a turbulence model's constructor that a Julia reference names, or None
    for a reference to anything else."""
    name, _, keyword = reference.partition(":")
    return keyword if name in me.TURBULENCE_TYPES.values() else None


def test_a_symbol_means_the_same_in_every_setup_of_a_problem():
    # but for the source of nu: viscosity(pb) where it is constant, the model where one sets
    # it, and for the turbulence models' constants, each the keyword of its own model. Each
    # of the package's problems names its own: the step's Re is not the cavity's.
    for problem, found in sections_by_problem().items():
        by_tex = {}
        for symbol in dict.fromkeys(symbol for section in found for symbol in section.symbols):
            first = by_tex.setdefault(symbol.tex, symbol)
            assert first.meaning == symbol.meaning, (problem, symbol.tex)
            keyword = model_keyword(symbol.julia)
            assert (first.julia == symbol.julia or symbol.tex == r"\nu"
                    or keyword is not None and model_keyword(first.julia) == keyword), (
                problem, symbol.tex)
    assert set(sections_by_problem()) == set(me.PROBLEMS)
    assert {symbol.julia for symbol in distinct_symbols() if symbol.tex == r"\nu"} == {
        "IncompressibleCFD.viscosity", "WithViscosity.model"}


#: The forms of a Julia reference: a keyword, a field, a method of the package.
JULIA = re.compile(r"[A-Za-z]\w*:\w+|[A-Z]\w*\.\w+|IncompressibleCFD\.\w+")


def test_each_julia_reference_has_a_form_the_package_can_be_checked_against():
    references = {symbol.julia for symbol in distinct_symbols() if symbol.julia}
    assert all(JULIA.fullmatch(reference) for reference in references), references
    assert {"LidDrivenCavity:Re", "LidDrivenCavity:ulid", "LidDrivenCavity:tramp",
            "LidDrivenCavity:Lx", "LidDrivenCavity:Ly", "NoSlip.wall_velocity",
            "Inflow.velocity"} <= references


@pytest.mark.parametrize("reference, shown", [
    ("LidDrivenCavity:Re", "LidDrivenCavity(Re = …)"),
    ("NoSlip.wall_velocity", "NoSlip(wall_velocity)"),
    ("IncompressibleCFD.viscosity", "IncompressibleCFD.viscosity"),
])
def test_a_julia_reference_reads_as_it_is_written_in_julia(reference, shown):
    assert me.julia_name(reference) == shown


def test_the_default_setup_is_the_cavity_with_its_lid():
    titles = [found.title for found in me.sections(me.Options())]
    assert titles == ["Mass and momentum", "Initial condition", "Boundary conditions", "Lid speed",
                      "Discretization", "Convection", "Time stepping"]
    walls = section(me.Options(), "Boundary conditions")
    assert walls.equations[2].startswith("u = U(t), \\quad v = 0")
    assert "the cavity's walls, which `LidDrivenCavity` has" in walls.text
    assert section(me.Options(), "Lid speed").equations == (r"U(t) = U_{\mathrm{lid}}",)


def test_each_side_gets_its_condition_where_it_lies():
    where = {"south": "y = 0", "east": "x = L_x", "north": "y = L_y", "west": "x = 0"}
    # A problem of the package takes the sides of its type (the problems' section below)
    for options in cavities():
        equations = section(options, "Boundary conditions").equations
        pairs = (options.south == "periodic") + (options.east == "periodic")
        assert len(equations) == 4 - pairs
        for side in me.SIDES:
            at = [equation for equation in equations if equation.endswith(where[side])]
            assert len(at) == (options.condition(side) != "periodic"), (options, side)


@pytest.mark.parametrize("condition, side, expected", [
    ("no_slip", "east", r"u = 0, \quad v = 0"),
    ("moving", "east", r"u = 0, \quad v = U_{\mathrm{E}}(y, t)"),
    ("moving", "south", r"u = U_{\mathrm{S}}(x, t), \quad v = 0"),
    ("free_slip", "west", r"u = 0, \quad \frac{\partial v}{\partial x} = 0"),
    ("free_slip", "north", r"\frac{\partial u}{\partial y} = 0, \quad v = 0"),
    ("inflow", "west", r"(u, v) = \mathbf{g}_{\mathrm{W}}(y, t)"),
    ("outflow", "east", r"\frac{\partial u}{\partial x} = 0, \quad "
                        r"\frac{\partial v}{\partial x} = 0, \quad p = 0"),
])
def test_each_condition_holds_the_velocity_as_the_package_does(condition, side, expected):
    options = me.normalise(me.Options(**{side: condition}))
    assert any(equation.startswith(expected)
               for equation in section(options, "Boundary conditions").equations)


def test_a_periodic_pair_gives_one_equation_for_the_velocity_and_the_pressure():
    options = me.Options(east="periodic", west="periodic")
    assert (r"\mathbf{u}(0, y, t) = \mathbf{u}(L_x, y, t), \quad p(0, y, t) = p(L_x, y, t)"
            in section(options, "Boundary conditions").equations)


def test_the_pressure_is_fixed_by_an_outflow_or_only_up_to_a_constant():
    for options in covering():
        sides = {options.condition(side) for side in me.SIDES}
        after = section(options, "Boundary conditions").after
        assert ("holds $p = 0$" in after) == ("outflow" in sides)
        assert ("up to a constant" in after) == ("outflow" not in sides)
        assert ("no net flow" in after) == ("inflow" in sides and "outflow" not in sides)


def test_sides_other_than_the_cavity_walls_name_the_method_that_sets_them():
    for options in cavities():
        text = section(options, "Boundary conditions").text
        assert ("IncompressibleCFD.boundary_conditions" in text) == (not options.cavity_walls)


def test_the_lid_speed_follows_the_lid_and_its_ramp():
    for options in covering():
        titles = [found.title for found in me.sections(options)]
        assert ("Lid speed" in titles) == options.lid
        if options.lid:
            (equation,) = section(options, "Lid speed").equations
            assert ("t_{\\mathrm{r}}" in equation) == options.ramp
    ramped = me.Options(ramp=True)
    assert "LidDrivenCavity:tramp" in {symbol.julia for symbol in me.symbols(ramped)}
    assert "equation (9)" in section(ramped, "Initial condition").text


def test_varying_data_is_mentioned_only_for_the_conditions_that_have_it():
    channel = section(me.Options(west="inflow", east="outflow"), "Boundary conditions").text
    assert "`Inflow((s, t) -> (u, v))`" in channel and "NoSlip((s, t)" not in channel
    layer = section(me.Options(south="moving"), "Boundary conditions").text
    assert "`NoSlip((s, t) -> u)`" in layer and "Inflow((s, t)" not in layer
    assert "may vary" not in section(me.Options(), "Boundary conditions").text


def test_the_covering_setups_have_every_part():
    covered = tuple(dict.fromkeys(section for options in covering()
                                  for section in me.sections(options)))

    def parts(found):
        return ({equation for section in found for equation in section.equations},
                {(section.title, section.text, section.after) for section in found},
                {symbol for section in found for symbol in section.symbols})
    assert parts(covered) == parts(distinct_sections())


def test_a_model_of_the_fluid_changes_only_the_momentum_balance():
    def without_numbers(found):
        return [replace(section, text=re.sub(r"\(\d+\)", "(N)", section.text),
                        after=re.sub(r"\(\d+\)", "(N)", section.after)) for section in found]
    # A problem of the package takes the fluid of its type
    for options in cavities():
        # MAC2 takes every model; another discretization says what is beyond it
        if (options.viscosity, options.density, options.discretization, options.convection,
                options.time_scheme) != ("constant", "constant", "mac2", "central", "rk3cn"):
            continue
        constant = without_numbers(me.sections(options))
        changed = [{"viscosity": model} for model in MODELS] + [
            {"density": model} for model in DENSITY_MODELS
            if model in me.choices("density", options)]
        for change in changed:
            varying = without_numbers(me.sections(replace(options, **change)))
            assert varying[0].title == "Mass and momentum" and varying[0] != constant[0]
            # A density that follows the scalar, c of two, also makes it act on the flow
            if change.get("density") == "scalar":
                assert varying[1].title == "Scalar transport"
                assert varying[1].text.endswith(
                    "$c$ sets the density, in the momentum balance above, and $T$ is passive."
                    if options.second_scalar else
                    "It sets the density, in the momentum balance above.")
                varying[1] = constant[1]
            # The time stepping says how RK3CN treats the model, in a note after it
            stepping = [i for i, found in enumerate(varying) if found.title == "Time stepping"]
            for i in stepping:
                assert varying[i].after.startswith(constant[i].after)
                varying[i] = constant[i]
            assert varying[1:] == constant[1:]


# ── the viscosity ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("model, equation, references", [
    ("prescribed", r"\nu = f_\nu(x, y, t)", {r"f_\nu(x, y, t)": "PrescribedViscosity.f"}),
    ("power_law", r"\nu = \min\left(\max\left(K \dot{\gamma}^{\,n - 1}, \nu_{\mathrm{min}}"
                  r"\right), \nu_{\mathrm{max}}\right)",
     {"K": "PowerLaw:consistency", "n": "PowerLaw:index",
      r"(\nu_{\mathrm{min}}, \nu_{\mathrm{max}})": "PowerLaw:bounds"}),
    ("bingham", r"\nu = \nu_{\mathrm{p}} + \tau_{\mathrm{y}}\, "
                r"\frac{1 - e^{-m \dot{\gamma}}}{\dot{\gamma}}",
     {r"\nu_{\mathrm{p}}": "Bingham:viscosity", r"\tau_{\mathrm{y}}": "Bingham:yield_stress",
      "m": "Bingham:regularization"}),
    ("carreau", r"\nu = \nu_\infty + (\nu_0 - \nu_\infty) "
                r"\left[1 + (\lambda \dot{\gamma})^2\right]^{(n_{\mathrm{C}} - 1)/2}",
     {r"\nu_0": "Carreau:zero_shear", r"\nu_\infty": "Carreau:infinite_shear",
      r"\lambda": "Carreau:time", r"n_{\mathrm{C}}": "Carreau:index"}),
])
def test_each_viscosity_model_gives_its_viscosity(model, equation, references):
    options = me.Options(viscosity=model)
    balance = section(options, "Mass and momentum")
    assert balance.equations[-1] == equation
    assert balance.equations[1].endswith(
        r"= -\nabla p + \nabla \cdot [2 \nu\, \mathbf{S}(\mathbf{u})]")
    found = {symbol.tex: symbol.julia for symbol in balance.symbols}
    assert references.items() <= found.items()
    assert found[r"\nu"] == "WithViscosity.model"
    assert "`WithViscosity(problem, model)`" in balance.after


def test_the_strain_rate_appears_only_where_the_viscosity_follows_it():
    for model in MODELS:
        balance = section(me.Options(viscosity=model), "Mass and momentum")
        follows = r"\dot{\gamma}" in {symbol.tex for symbol in balance.symbols}
        assert follows == (model != "prescribed")
        assert (r"\dot{\gamma} = \sqrt{2\, \mathbf{S} : \mathbf{S}}" in balance.equations[2]) \
            == follows


def test_a_viscosity_model_leaves_out_the_reynolds_number():
    for options in model_setups():
        if options.viscosity == "constant":
            continue
        found = {symbol.tex for symbol in me.symbols(options)}
        assert r"\mathrm{Re}" not in found
        # The lid speed still takes U_lid, which no longer sets the viscosity
        assert (r"U_{\mathrm{lid}}" in found) == options.lid


@pytest.mark.parametrize("model, text", [
    ("prescribed", "Its viscosity is prescribed in space and time."),
    ("power_law", "The fluid follows a power law."),
    ("bingham", "The fluid is a Bingham plastic."),
    ("carreau", "The fluid is a Carreau fluid."),
])
def test_the_summary_names_the_viscosity(model, text):
    assert me.summary(me.Options(viscosity=model)).endswith(" " + text)
    assert me.summary(me.Options(viscosity=model, scalar=True)).startswith(
        me.summary(me.Options(viscosity=model)) + " It carries a scalar")


def test_the_assumptions_follow_the_viscosity():
    assert "Newtonian, with a constant density and viscosity" in me.assumptions(me.Options())[0]
    for model in MODELS:
        found = me.assumptions(me.Options(viscosity=model))
        assert found[0] == "The fluid is incompressible, with a constant density."
        assert any(("generalized Newtonian" in text) == (model != "prescribed") for text in found)
    assert any("regularized" in text for text in me.assumptions(me.Options(viscosity="bingham")))
    assert me.assumptions(me.Options(viscosity="carreau", scalar=True, buoyancy=True))[0] == \
        "The fluid is incompressible."


# ── the turbulence model ─────────────────────────────────────────────────────

KEPSILON = me.Options(viscosity="k_epsilon")


def test_a_turbulence_model_closes_a_flow_without_a_scalar_of_constant_density():
    assert set(me.choices("viscosity", me.Options())) == set(me.VISCOSITIES)
    assert set(me.choices("viscosity", me.Options(scalar=True))) == (
        set(me.VISCOSITIES) - set(me.TURBULENCE_MODELS))
    assert me.choices("density", KEPSILON) == {"constant": "Constant"}
    # A scalar picked with the model takes the viscosity back to a constant one
    assert me.normalise(replace(KEPSILON, scalar=True)) == me.Options(scalar=True)
    assert me.normalise(replace(KEPSILON, density="prescribed")) == KEPSILON
    assert KEPSILON.turbulent and not me.Options(viscosity="bingham").turbulent
    assert me.to_query(KEPSILON) == {"viscosity": "k_epsilon"}
    assert me.from_config(me.to_config(KEPSILON)) == KEPSILON
    # The viscosity comes after the scalars, on which its choices depend, as in the sidebar
    names = list(me.OPTION_NAMES)
    assert names.index("second_scalar_buoyancy") < names.index("viscosity") < names.index(
        "density")


def test_the_eddy_viscosity_joins_the_fluid_s_in_the_stress():
    balance = section(KEPSILON, "Mass and momentum")
    assert balance.equations[1].endswith(
        r"= -\nabla p + \nabla \cdot [2 (\nu + \nu_t)\, \mathbf{S}(\mathbf{u})]")
    assert balance.equations[2:] == (
        r"\mathbf{S}(\mathbf{u}) = \frac{1}{2} (\nabla \mathbf{u} + \nabla \mathbf{u}^{\mathrm{T}})",
        r"\nu = \frac{|U_{\mathrm{lid}}|}{\mathrm{Re}}")
    found = {symbol.tex: symbol.julia for symbol in balance.symbols}
    # Re still sets the fluid's own viscosity
    assert found[r"\nu"] == "IncompressibleCFD.viscosity"
    assert found[r"\mathrm{Re}"] == "LidDrivenCavity:Re"
    assert found[r"\nu_t"] == "IncompressibleCFD.eddy_viscosity"
    assert "`WithViscosity(problem, KEpsilon())`" in balance.after
    assert r"$\frac{2}{3} k$, which $p$ takes up" in balance.after


def test_the_k_epsilon_model_carries_k_and_epsilon_and_sets_the_eddy_viscosity():
    model = section(KEPSILON, "Turbulence model")
    assert model.equations == (
        r"\frac{\partial k}{\partial t} + \nabla \cdot (\mathbf{u}\, k) = \nabla \cdot "
        r"\left[\left(\nu + \frac{\nu_t}{\sigma_k}\right) \nabla k\right] + P_k - \varepsilon",
        r"\frac{\partial \varepsilon}{\partial t} + \nabla \cdot (\mathbf{u}\, \varepsilon) = "
        r"\nabla \cdot \left[\left(\nu + \frac{\nu_t}{\sigma_\varepsilon}\right) \nabla "
        r"\varepsilon\right] + \frac{\varepsilon}{k} \left(C_1 P_k - C_2 \varepsilon\right)",
        r"\nu_t = C_\mu \frac{k^2}{\varepsilon}, \quad P_k = \nu_t \dot{\gamma}^2, \quad "
        r"\dot{\gamma} = \sqrt{2\, \mathbf{S} : \mathbf{S}}")
    found = {symbol.tex: symbol.julia for symbol in model.symbols}
    assert {r"C_\mu": "KEpsilon:Cμ", "C_1": "KEpsilon:C1", "C_2": "KEpsilon:C2",
            r"\sigma_k": "KEpsilon:σk", r"\sigma_\varepsilon": "KEpsilon:σε"}.items() <= found.items()
    # KEpsilon's defaults
    for value in ("$C_\\mu = 0.09$", "$C_1 = 1.44$", "$C_2 = 1.92$", "$\\sigma_k = 1$",
                  "$\\sigma_\\varepsilon = 1.3$"):
        assert value in model.after
    titles = [found.title for found in me.sections(KEPSILON)]
    assert titles == ["Mass and momentum", "Turbulence model", "Wall functions",
                      "Initial condition", "Boundary conditions", "Turbulence boundary conditions",
                      "Lid speed", "Discretization", "Convection", "Time stepping",
                      "Stepping k and ε"]


def test_the_wall_functions_come_with_a_no_slip_wall():
    walls = section(KEPSILON, "Wall functions")
    assert walls.equations[0] == (r"\tau_w = \frac{\varkappa\, u_* (u_p - u_w)}{\ln(E y^*)}, "
                                  r"\quad u_* = C_\mu^{1/4} \sqrt{k_p}, \quad "
                                  r"y^* = \frac{u_* y_p}{\nu}")
    assert r"\varepsilon_p = \frac{C_\mu^{3/4} k_p^{3/2}}{\varkappa y_p}" in walls.equations[1]
    found = {symbol.tex: symbol.julia for symbol in walls.symbols}
    assert found[r"\varkappa"] == "KEpsilon:κ" and found["E"] == "KEpsilon:E"
    assert found[r"\tau_w"] == "IncompressibleCFD.wall_shear_stress"
    assert "11.53 with the defaults $\\varkappa = 0.41$ and $E = 9.8$" in walls.after
    # A moving wall is a no-slip wall too; a box periodic both ways, or between free-slip
    # walls, has none
    for options, walled in ((replace(KEPSILON, north="free_slip"), True),
                            (me.Options(viscosity="k_epsilon", south="moving", east="periodic",
                                        north="free_slip"), True),
                            (me.normalise(me.Options(viscosity="k_epsilon", south="periodic",
                                                     east="periodic")), False),
                            (me.normalise(me.Options(viscosity="k_epsilon", south="free_slip",
                                                     north="free_slip", east="periodic")), False)):
        titles = [found.title for found in me.sections(options)]
        assert ("Wall functions" in titles) == walled, options
        assert any("log law" in text for text in me.assumptions(options)) == walled
        stepping = section(options, "Stepping k and ε").after
        assert ("log law's production" in stepping) == walled


def test_k_and_epsilon_start_as_kepsilon_has_them():
    initial = section(KEPSILON, "Initial condition")
    assert initial.equations[1:] == (
        r"k(x, y, 0) = k_0, \quad \varepsilon(x, y, 0) = \varepsilon_0",
        r"k_0 = \frac{3}{2} (0.05\, U)^2, \quad "
        r"\varepsilon_0 = \frac{C_\mu^{3/4} k_0^{3/2}}{0.07\, \ell}")
    found = {symbol.tex: symbol.julia for symbol in initial.symbols}
    assert found[r"k_0, \varepsilon_0"] == "KEpsilon:initial"
    assert found["U"] == "IncompressibleCFD.velocity_scale"
    assert "5% of the velocity scale $U$" in initial.text


@pytest.mark.parametrize("side, condition, expected", [
    ("south", "no_slip", r"\frac{\partial k}{\partial y} = 0, \quad "
                         r"\frac{\partial \varepsilon}{\partial y} = 0 \qquad \mathrm{at}\ y = 0"),
    ("north", "free_slip", r"\frac{\partial k}{\partial y} = 0, \quad "
                           r"\frac{\partial \varepsilon}{\partial y} = 0 \qquad "
                           r"\mathrm{at}\ y = L_y"),
    ("east", "outflow", r"\frac{\partial k}{\partial x} = 0, \quad "
                        r"\frac{\partial \varepsilon}{\partial x} = 0 \qquad \mathrm{at}\ x = L_x"),
    ("east", "periodic", r"k(0, y, t) = k(L_x, y, t), \quad "
                         r"\varepsilon(0, y, t) = \varepsilon(L_x, y, t)"),
])
def test_k_and_epsilon_take_a_condition_on_each_side(side, condition, expected):
    options = me.normalise(replace(KEPSILON, **{side: condition}))
    conditions = section(options, "Turbulence boundary conditions")
    assert expected in conditions.equations
    assert len(conditions.equations) == len(section(options, "Boundary conditions").equations)
    assert not conditions.symbols
    assert "`Dirichlet((s, t) -> k)`" not in conditions.text


@pytest.mark.parametrize("model", ["k_epsilon", "sst"])
def test_an_inflow_leaves_the_k_epsilon_model_and_sst_out(model):
    assert model in me.choices("viscosity", me.Options(east="outflow"))
    assert model not in me.choices("viscosity", me.Options(west="inflow"))
    assert me.normalise(me.Options(viscosity=model, west="inflow")).viscosity == "constant"
    assert {"k_omega", "spalart_allmaras", *me.LOW_RE_MODELS} <= set(
        me.choices("viscosity", me.Options(west="inflow")))


def test_mac2_steps_k_and_epsilon_after_the_flow_in_substeps():
    stepping = section(KEPSILON, "Stepping k and ε")
    assert stepping.equations[2] == (r"\Delta t_{\mathrm{s}} = \frac{\Delta t}{N_{\mathrm{s}}}, "
                                     r"\quad N_{\mathrm{s}} = \left\lceil \frac{\Delta t\, "
                                     r"\Lambda}{0.4} \right\rceil")
    assert "`KEpsilon(scheme = …)`, `VanLeer()` by default" in stepping.text
    # Only MAC2 takes a turbulence model, and its time scheme the model's note
    for name in ("mac4", "dgsem"):
        options = replace(KEPSILON, discretization=name)
        assert "Stepping k and ε" not in [found.title for found in me.sections(options)]
        reason = {"mac4": "MAC4", "dgsem": "The DGSEM"}[name]
        assert me.unsupported(options) == [f"{reason} takes no turbulence model, which MAC2 "
                                           "alone takes."]


def test_the_explicit_schemes_take_dt_with_a_turbulence_model():
    for scheme in me.TIME_SCHEMES:
        after = section(replace(KEPSILON, time_scheme=scheme), "Time stepping").after
        assert ("`dt` gives the step" in after) == (scheme != "rk3cn")
        assert ("1.2 times the largest viscosity" in after) == (scheme == "rk3cn")
        assert "`dt` gives the step" not in section(me.Options(time_scheme=scheme),
                                                    "Time stepping").after


def test_the_summary_and_assumptions_name_the_turbulence():
    assert me.summary(KEPSILON).endswith(
        " The flow is turbulent, closed by the k-ε model with wall functions.")
    found = me.assumptions(KEPSILON)
    assert found[0] == "The fluid is incompressible and Newtonian, with a constant density and " \
                       "viscosity."
    assert found[1] == "The mean flow is two-dimensional, and no body force acts on it."
    assert any("Boussinesq's hypothesis" in text for text in found)
    assert any("Reynolds-averaged" in text for text in found)


# ── the low-Reynolds-number k-ε models ───────────────────────────────────────

LAUNDER_SHARMA = me.Options(viscosity="launder_sharma")
CHIEN = me.Options(viscosity="chien")
LOW_RE = (LAUNDER_SHARMA, CHIEN)


@pytest.mark.parametrize("options", LOW_RE)
def test_a_low_reynolds_number_model_closes_a_flow_as_the_k_epsilon_model_does(options):
    assert options.turbulent and options.low_re and not KEPSILON.low_re
    assert me.choices("density", options) == {"constant": "Constant"}
    assert me.normalise(replace(options, scalar=True)) == me.Options(scalar=True)
    assert me.to_query(options) == {"viscosity": options.viscosity}
    assert me.from_config(me.to_config(options)) == options
    titles = [found.title for found in me.sections(options)]
    assert titles == ["Mass and momentum", "Turbulence model", "Damping functions",
                      "Initial condition", "Boundary conditions", "Turbulence boundary conditions",
                      "Lid speed", "Discretization", "Convection", "Time stepping",
                      "Stepping k and ε"]
    kind = me.TURBULENCE_TYPES[options.viscosity]
    assert f"`WithViscosity(problem, {kind}())`" in section(options, "Mass and momentum").after


def test_launder_and_sharma_s_model_takes_the_dissipation_less_its_value_at_the_wall():
    model = section(LAUNDER_SHARMA, "Turbulence model")
    assert model.equations == (
        r"\frac{\partial k}{\partial t} + \nabla \cdot (\mathbf{u}\, k) = \nabla \cdot "
        r"\left[\left(\nu + \frac{\nu_t}{\sigma_k}\right) \nabla k\right] + P_k - "
        r"\tilde{\varepsilon} - 2 \nu |\nabla \sqrt{k}|^2",
        r"\frac{\partial \tilde{\varepsilon}}{\partial t} + \nabla \cdot (\mathbf{u}\, "
        r"\tilde{\varepsilon}) = \nabla \cdot \left[\left(\nu + "
        r"\frac{\nu_t}{\sigma_\varepsilon}\right) \nabla \tilde{\varepsilon}\right] + "
        r"\frac{\tilde{\varepsilon}}{k} \left(C_1 P_k - C_2 f_2 \tilde{\varepsilon}\right) "
        r"+ 2 \nu \nu_t \vert \nabla \nabla \mathbf{u} \vert^2",
        r"\nu_t = C_\mu f_\mu \frac{k^2}{\tilde{\varepsilon}}, \quad P_k = \nu_t "
        r"\dot{\gamma}^2, \quad \dot{\gamma} = \sqrt{2\, \mathbf{S} : \mathbf{S}}")
    found = {symbol.tex: symbol.julia for symbol in model.symbols}
    assert {r"C_\mu": "LaunderSharmaKEpsilon:Cμ", "C_1": "LaunderSharmaKEpsilon:C1",
            "C_2": "LaunderSharmaKEpsilon:C2", r"\sigma_k": "LaunderSharmaKEpsilon:σk",
            r"\sigma_\varepsilon": "LaunderSharmaKEpsilon:σε"}.items() <= found.items()
    # LaunderSharmaKEpsilon's defaults
    for value in ("$C_\\mu = 0.09$", "$C_1 = 1.44$", "$C_2 = 1.92$", "$\\sigma_k = 1$",
                  "$\\sigma_\\varepsilon = 1.3$"):
        assert value in model.after
    assert "OpenFOAM's `LaunderSharmaKE`" in model.text
    damping = section(LAUNDER_SHARMA, "Damping functions")
    assert damping.equations == (
        r"f_\mu = \exp\left(-\frac{3.4}{(1 + \mathrm{Re}_t / 50)^2}\right), \quad "
        r"f_2 = 1 - 0.3 \exp(-\mathrm{Re}_t^2)",
        r"\mathrm{Re}_t = \frac{k^2}{\nu \tilde{\varepsilon}}")
    assert "`MAC2(4, Ny; y = ClusteredSpacing(2.5))`" in damping.after


def test_chien_s_model_takes_the_distance_from_the_nearest_wall():
    model = section(CHIEN, "Turbulence model")
    assert model.equations[0].endswith(
        r"+ P_k - \tilde{\varepsilon} - \frac{2 \nu k}{d^2}")
    assert model.equations[1].endswith(
        r"\left(C_1 P_k - C_2 f_2 \tilde{\varepsilon}\right) - "
        r"\frac{2 \nu \tilde{\varepsilon}}{d^2}\, e^{-y^+ / 2}")
    for value in ("$C_\\mu = 0.09$", "$C_1 = 1.35$", "$C_2 = 1.8$"):
        assert value in model.after
    assert "NASA's Turbulence Modeling Resource" in model.text
    damping = section(CHIEN, "Damping functions")
    assert damping.equations == (
        r"f_\mu = 1 - e^{-0.0115\, y^+}, \quad f_2 = 1 - \frac{0.4}{1.8} "
        r"\exp\left(-\left(\frac{\mathrm{Re}_t}{6}\right)^2\right)",
        r"\mathrm{Re}_t = \frac{k^2}{\nu \tilde{\varepsilon}}, \quad "
        r"y^+ = \frac{u_\tau d}{\nu}, \quad "
        r"u_\tau = \sqrt{\nu \left|\frac{\partial u_t}{\partial n}\right|}")
    assert "at least 4 cells across the walls" in damping.after
    # Without a no-slip wall d is infinite, and there is no sublayer to resolve
    box = me.normalise(replace(CHIEN, **dict.fromkeys(me.SIDES, "periodic")))
    assert section(box, "Damping functions").after == (
        "Without a no-slip wall $d = \\infty$: the terms in $d$ vanish and $f_\\mu = 1$.")
    assert section(me.normalise(replace(box, viscosity="launder_sharma")),
                   "Damping functions").after == ""
    assert not any("$y^+$" in text for text in me.assumptions(box))


@pytest.mark.parametrize("options", LOW_RE)
def test_k_and_the_dissipation_vanish_on_a_no_slip_wall(options):
    kind = me.TURBULENCE_TYPES[options.viscosity]
    wall = r"k = 0, \quad \tilde{\varepsilon} = 0 \qquad \mathrm{at}\ y = 0"
    conditions = section(options, "Turbulence boundary conditions")
    assert conditions.equations[0] == wall
    assert "by default zero on a no-slip wall, `Dirichlet(0.0)`" in conditions.text
    assert f"`{kind}(bcs = (k = sides, ε = sides))`" in conditions.text
    assert "`wall_shear_stress`" in conditions.after
    # An inflow brings its own values, and the walls then take theirs from the same bcs
    inflow = section(me.normalise(replace(options, west="inflow")),
                     "Turbulence boundary conditions")
    assert inflow.equations[-1] == (
        r"k = k_{\mathrm{W}}(y, t), \quad \tilde{\varepsilon} = "
        r"\tilde{\varepsilon}_{\mathrm{W}}(y, t) \qquad \mathrm{at}\ x = 0")
    assert {symbol.julia for symbol in inflow.symbols} == {f"{kind}:bcs"}
    assert "a no-slip wall then takes its `Dirichlet(0.0)` from them too" in inflow.text
    # A moving wall is a no-slip wall, and a free-slip one takes no flux
    layer = section(me.normalise(replace(options, south="moving", east="periodic",
                                         north="free_slip")), "Turbulence boundary conditions")
    assert layer.equations[0] == wall
    assert layer.equations[-1].startswith(r"\frac{\partial k}{\partial y} = 0")
    initial = section(options, "Initial condition")
    assert initial.equations[1] == (r"k(x, y, 0) = k_0, \quad \tilde{\varepsilon}(x, y, 0) = "
                                    r"\tilde{\varepsilon}_0")
    references = {symbol.tex: symbol.julia for symbol in initial.symbols}
    assert references[r"k_0, \tilde{\varepsilon}_0"] == f"{kind}:initial"
    assert f"as `{kind}` has them without `initial` values" in initial.text


def test_mac2_steps_a_low_reynolds_number_model_with_its_diffusion_along_y_implicit():
    factors = {
        "launder_sharma": r"a_k = 1 + \Delta t_{\mathrm{s}}\, \frac{\tilde{\varepsilon} + 2 \nu "
                          r"|\nabla \sqrt{k}|^2}{k}, \quad a_\varepsilon = 1 + "
                          r"\Delta t_{\mathrm{s}}\, C_2 f_2 \frac{\tilde{\varepsilon}}{k}",
        "chien": r"a_k = 1 + \Delta t_{\mathrm{s}} \left(\frac{\tilde{\varepsilon}}{k} + "
                 r"\frac{2 \nu}{d^2}\right), \quad a_\varepsilon = 1 + \Delta t_{\mathrm{s}} "
                 r"\left(C_2 f_2 \frac{\tilde{\varepsilon}}{k} + \frac{2 \nu}{d^2}\, "
                 r"e^{-y^+ / 2}\right)"}
    for options in LOW_RE:
        stepping = section(options, "Stepping k and ε")
        assert stepping.equations[0] == (r"a_k k' - \Delta t_{\mathrm{s}}\, \partial_y "
                                         r"(\Gamma_k\, \partial_y k') = k + "
                                         r"\Delta t_{\mathrm{s}} R_k")
        assert stepping.equations[4] == factors[options.viscosity]
        assert stepping.equations[-2] == section(KEPSILON, "Stepping k and ε").equations[2]
        assert stepping.equations[-1].endswith(
            r"\Gamma = \nu + \frac{\nu_t}{\min(\sigma_k, \sigma_\varepsilon)}")
        assert "a tridiagonal system along each column of cells" in stepping.text
        kind = me.TURBULENCE_TYPES[options.viscosity]
        assert f"`{kind}(scheme = …)`, `VanLeer()` by default" in stepping.text
    # Launder & Sharma's source of the dissipation is explicit; Chien's is in its factor
    assert section(LAUNDER_SHARMA, "Stepping k and ε").equations[3].endswith(
        r"+ 2 \nu \nu_t \vert \nabla \nabla \mathbf{u} \vert^2")
    assert section(CHIEN, "Stepping k and ε").equations[3].endswith(
        r"C_1 \frac{\tilde{\varepsilon}}{k} P_k")


def test_the_summary_and_assumptions_name_the_low_reynolds_number_model():
    assert me.summary(LAUNDER_SHARMA).endswith(
        " The flow is turbulent, closed by Launder & Sharma's low-Reynolds-number k-ε model.")
    assert me.summary(CHIEN).endswith(
        " The flow is turbulent, closed by Chien's low-Reynolds-number k-ε model.")
    for options in LOW_RE:
        found = me.assumptions(options)
        assert any("the model's damping functions carry it across the viscous sublayer" in text
                   for text in found)
        assert any(text.startswith("The grid resolves the viscous sublayer") for text in found)
        assert not any("log law" in text for text in found)


# ── the grid ─────────────────────────────────────────────────────────────────

def test_stretched_cells_only_add_the_grid():
    for options in covering():
        if (options.x_spacing, options.y_spacing, options.discretization) != (
                "uniform", "uniform", "mac2"):
            continue
        if options.blocks or options.tracked:
            continue                        # a block, a volume fraction or a level set takes
                                            # uniform cells only
        uniform = me.sections(options)
        for x, y in (("west", "uniform"), ("uniform", "mapped"), ("both", "north")):
            stretched = me.sections(replace(options, x_spacing=x, y_spacing=y))
            assert stretched[:-1] == uniform and stretched[-1].title == "Grid"
    assert "Grid" not in [found.title for found in me.sections(me.Options())]


@pytest.mark.parametrize("d, spacing, maps", [
    ("x", "both", [r"s_x(\xi) = \frac{1}{2} \left(1 + \frac{\tanh(\beta_x (2 \xi - 1))}"
                   r"{\tanh \beta_x}\right)"]),
    # Toward the low side the map is steepest at the high side, where the cells are widest
    ("x", "west", [r"s_x(\xi) = 1 + \frac{\tanh(\beta_x (\xi - 1))}{\tanh \beta_x}"]),
    ("x", "east", [r"s_x(\xi) = \frac{\tanh(\beta_x \xi)}{\tanh \beta_x}"]),
    ("y", "south", [r"s_y(\xi) = 1 + \frac{\tanh(\beta_y (\xi - 1))}{\tanh \beta_y}"]),
    ("y", "north", [r"s_y(\xi) = \frac{\tanh(\beta_y \xi)}{\tanh \beta_y}"]),
    ("y", "mapped", []),
])
def test_each_spacing_lays_out_the_faces_by_its_map(d, spacing, maps):
    grid = section(me.Options(**{f"{d}_spacing": spacing}), "Grid")
    faces = (rf"{d}_i = L_{d}\, s_{d}\left(\frac{{i - 1}}{{N_{d}}}\right), "
             rf"\quad i = 1, \ldots, N_{d} + 1")
    other = "y" if d == "x" else "x"
    uniform = (rf"{other}_i = L_{other}\, \frac{{i - 1}}{{N_{other}}}, "
               rf"\quad i = 1, \ldots, N_{other} + 1")
    expected = [faces, *maps]
    assert list(grid.equations) == (expected + [uniform] if d == "x" else [uniform] + expected)


def test_the_grid_names_the_spacings_it_uses():
    grid = section(me.Options(x_spacing="west", y_spacing="mapped"), "Grid")
    assert ("along $x$ by `ClusteredSpacing(β; toward = :west)` and along $y$ by "
            "`MappedSpacing(s)`" in grid.text)
    references = {symbol.tex: symbol.julia for symbol in grid.symbols}
    assert references == {r"\xi": "", "x_i": "IncompressibleCFD.cell_faces",
                          "y_i": "IncompressibleCFD.cell_faces", "N_x": "MAC2.Nx",
                          "N_y": "MAC2.Ny", "L_x": "LidDrivenCavity:Lx",
                          "L_y": "LidDrivenCavity:Ly", r"s_x(\xi)": "MAC2:x",
                          r"s_y(\xi)": "MAC2:y", r"\beta_x": "ClusteredSpacing.β"}
    assert "along $x$ by `UniformSpacing()`" in section(me.Options(y_spacing="both"), "Grid").text
    mapped = section(me.Options(x_spacing="mapped"), "Grid")
    assert r"\xi" not in {symbol.tex for symbol in mapped.symbols}


def test_one_sided_cells_across_periodic_sides_are_flagged():
    flagged = section(me.normalise(me.Options(east="periodic", x_spacing="east")), "Grid")
    assert "where the widths jump along $x$, the TVD limiters clip" in flagged.after
    matched = section(me.normalise(me.Options(east="periodic", x_spacing="both")), "Grid")
    assert "TVD" not in matched.after


@pytest.mark.parametrize("options, text", [
    (me.Options(x_spacing="west", y_spacing="mapped"),
     " Its cells are clustered toward the west side along $x$ and laid out by a map of "
     "one's own along $y$."),
    (me.Options(y_spacing="both"),
     " Its cells are uniform along $x$ and clustered toward both sides along $y$."),
])
def test_the_summary_names_stretched_cells(options, text):
    assert me.summary(options).endswith(text)
    assert "cells" not in me.summary(me.Options())


# ── the discretization ───────────────────────────────────────────────────────

def test_the_discretization_comes_before_the_grid():
    titles = [found.title for found in me.sections(me.Options(x_spacing="both"))]
    assert titles[-4:] == ["Discretization", "Convection", "Time stepping", "Grid"]
    assert [found.title for found in me.sections(me.Options())][-3] == "Discretization"


@pytest.mark.parametrize("name, unknowns, order, references", [
    ("mac2", r"p_{i,j} \approx p(x_{i-1/2}, y_{j-1/2})",
     r"\Vert \mathbf{u}_h - \mathbf{u} \Vert = O(h^2)",
     {"N_x": "MAC2.Nx", "N_y": "MAC2.Ny", "x_i": "IncompressibleCFD.cell_faces"}),
    ("mac4", r"u_{i,j} \approx u(x_i, y_{j-1/2})",
     r"\Vert \mathbf{u}_h - \mathbf{u} \Vert = O(h^4)", {"N": ""}),
    ("dgsem", r"\mathbf{u}_h \vert_{\Omega_e} \in Q_q(\Omega_e)^2, \quad "
              r"p_h \vert_{\Omega_e} \in Q_{q-1}(\Omega_e)",
     r"\Vert \mathbf{u}_h - \mathbf{u} \Vert = O(h^{q+1}), \quad "
     r"\Vert p_h - p \Vert \approx O(h^q)",
     {"K_x": "DGSEM.Kx", "K_y": "DGSEM.Ky", "q": "DGSEM.p"}),
])
def test_each_discretization_sets_out_its_unknowns_and_order(name, unknowns, order, references):
    found = section(me.Options(discretization=name), "Discretization")
    assert unknowns in found.equations[0]
    assert found.equations[-1] == order
    julia = {symbol.tex: symbol.julia for symbol in found.symbols}
    assert references.items() <= julia.items()
    constructor = {"mac2": "`MAC2(Nx, Ny)`", "mac4": "`MAC4(N)`", "dgsem": "`DGSEM(Kx, Ky, p)`"}
    assert found.text.startswith(constructor[name])


@pytest.mark.parametrize("options, reasons", [
    (me.Options(scalar=True, viscosity="bingham", density="scalar", x_spacing="both"), []),
    (me.Options(discretization="mac4"), []),
    (me.Options(discretization="mac4", north="free_slip", scalar=True),
     ["MAC4 imposes the cavity's walls only.", "MAC4 carries no scalar."]),
    (me.Options(discretization="mac4", viscosity="carreau", y_spacing="mapped"),
     ["MAC4 refuses a variable viscosity.", "MAC4 has uniform cells only."]),
    (me.Options(discretization="dgsem", east="outflow", west="inflow", scalar=True,
                buoyancy=True), []),
    (me.Options(discretization="dgsem", density="prescribed", x_spacing="west"),
     ["The DGSEM refuses a variable density.", "The DGSEM has uniform elements only."]),
])
def test_a_setup_beyond_its_discretization_says_why(options, reasons):
    assert me.unsupported(options) == reasons
    text = section(options, "Discretization").text
    assert (("This setup is beyond it: " + " ".join(reasons)) in text) == bool(reasons)


@pytest.mark.parametrize("name, text", [
    ("mac2", ""), ("mac4", " MAC4 discretizes it."), ("dgsem", " The DGSEM discretizes it."),
])
def test_the_summary_names_a_discretization_but_the_default(name, text):
    plain = me.summary(me.Options())
    assert me.summary(me.Options(discretization=name)) == plain + text


# ── the convection scheme ────────────────────────────────────────────────────

@pytest.mark.parametrize("scheme, face", [
    ("central", r"\hat{\theta}_f = \frac{\theta_L + \theta_R}{2}"),
    ("blend", r"\hat{\theta}_f = \frac{\theta_L + \theta_R}{2} - \frac{\gamma}{2}\, "
              r"\mathrm{sign}(\bar{u}_f) (\theta_R - \theta_L)"),
])
def test_central_and_blended_convection_take_the_values_either_side(scheme, face):
    found = section(me.Options(convection=scheme), "Convection")
    assert found.equations[0].startswith(r"\nabla \cdot (\mathbf{u}\, \theta) \approx ")
    assert found.equations[1:] == (face,)
    julia = {symbol.tex: symbol.julia for symbol in found.symbols}
    assert julia[r"\hat{\theta}_f"] == "MAC2:scheme"
    assert julia.get(r"\gamma") == ("Blend.γ" if scheme == "blend" else None)


@pytest.mark.parametrize("scheme, limiter", [
    ("van_leer", r"\frac{r + |r|}{1 + |r|}"),
    ("koren", r"\min\left(2r, \frac{1 + 2r}{3}, 2\right)"),
    ("minmod", r"\max\left(0, \min(1, r)\right)"),
    ("superbee", r"\min(2r, 1), \min(r, 2)"),
    ("mc", r"\min\left(2r, \frac{1 + r}{2}, 2\right)"),
])
def test_each_limiter_bounds_the_upwind_slope(scheme, limiter):
    found = section(me.Options(convection=scheme), "Convection")
    assert found.equations[1].startswith(r"\hat{\theta}_f = \theta_U + \frac{1}{2}\, \psi(r)")
    assert found.equations[2].startswith(r"\psi(r) = ") and limiter in found.equations[2]
    julia = {symbol.tex: symbol.julia for symbol in found.symbols}
    assert julia[r"\psi(r)"] == "IncompressibleCFD.limiter"
    assert "beyond a wall or an inflow" in found.after


def test_each_limiter_is_zero_for_a_new_extremum_and_central_on_a_smooth_slope():
    # The limiters as the page writes them, read back in Python
    python = {name: tex.split(" = ", 1)[1] for name, tex in me.LIMITERS.items()}
    for name, tex in python.items():
        tex = (tex.replace(r"\left", "").replace(r"\right", "").replace(r"\max", "max")
               .replace(r"\min", "min").replace("2r", "2*r"))
        tex = re.sub(r"\\frac\{(.+?)\}\{(.+?)\}", r"((\1)/(\2))", tex)
        tex = re.sub(r"\|r\|", "abs(r)", tex)
        def psi(r, tex=tex):
            return eval(tex, {"max": max, "min": min, "abs": abs, "r": r})
        assert psi(1.0) == pytest.approx(1.0), name
        assert psi(-0.5) == 0 and psi(0.0) == 0, name
        assert 0 <= psi(10.0) <= 2, name


def test_the_scalar_takes_the_convection_of_the_velocity():
    assert "scalar_scheme" in section(me.Options(scalar=True), "Convection").after
    assert "scalar" not in section(me.Options(), "Convection").after


@pytest.mark.parametrize("discretization, reason", [
    ("mac4", "MAC4 convects by central differences only."),
    ("dgsem", "The DGSEM convects with an upwind flux, not a scheme of MAC2's."),
])
def test_convection_schemes_are_mac2s(discretization, reason):
    options = me.Options(discretization=discretization)
    assert "Convection" not in [found.title for found in me.sections(options)]
    assert me.unsupported(options) == []
    for scheme in set(me.CONVECTIONS) - {"central"}:
        assert me.unsupported(replace(options, convection=scheme)) == [reason]


@pytest.mark.parametrize("scheme, text", [
    ("central", ""), ("blend", " A blend of central and upwind differences convects it."),
    ("van_leer", " The VanLeer limiter convects it."), ("mc", " The MC limiter convects it."),
])
def test_the_summary_names_a_convection_scheme_but_central(scheme, text):
    assert me.summary(me.Options(convection=scheme)) == me.summary(me.Options()) + text


# ── the time scheme ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("scheme, predictor, update, step", [
    ("euler", r"\mathbf{u}^* = \mathbf{u}^n + \Delta t \left(\mathbf{F}^n - \nabla p^n\right)",
     r"p^{n+1} = p^{n} + \phi", r"\frac{2 \nu}{U^2}"),
    ("ab2", r"\frac{3}{2} \mathbf{F}^n - \frac{1}{2} \mathbf{F}^{n-1}",
     r"p^{n+1} = p^{n} + \phi", r"\frac{h_\nu^2}{8 \nu}"),
    ("rk3", r"\gamma_k \mathbf{F}^{k-1} + \rho_k \mathbf{F}^{k-2} - 2 \alpha_k \nabla p^{k-1}",
     r"p^{k} = p^{k-1} + \phi", r"\frac{2.51\, h_\nu^2}{8 \nu}"),
    ("rk3cn", r"\mathbf{u}^* - \alpha_k \Delta t\, \nu \nabla^2 \mathbf{u}^* = ",
     r"p^{k} = p^{k-1} + \phi - \frac{\nu}{2} \nabla \cdot \mathbf{u}^*",
     r"\Delta t = \sigma\, \frac{\sqrt{3}\, h_c}{2 U}"),
])
def test_each_time_scheme_predicts_projects_and_sets_its_step(scheme, predictor, update, step):
    found = section(me.Options(time_scheme=scheme), "Time stepping")
    assert predictor in found.equations[0]
    assert found.equations[1].endswith(update)
    assert step in found.equations[-1]
    runge_kutta = scheme in ("rk3", "rk3cn")
    assert len(found.equations) == (4 if runge_kutta else 3)
    assert (r"\sigma" in {symbol.tex for symbol in found.symbols}) == runge_kutta
    julia = {symbol.tex: symbol.julia for symbol in found.symbols}
    assert julia[r"\Delta t"] == "simulate:dt"
    assert julia["U"] == "IncompressibleCFD.velocity_scale"


def test_the_runge_kutta_schemes_name_their_coefficients_and_safety():
    for scheme, (central, biased) in {"rk3": ("0.7", "0.4"), "rk3cn": ("1.5", "0.8")}.items():
        found = section(me.Options(time_scheme=scheme), "Time stepping")
        assert r"\left(\frac{8}{15}, 0\right)" in found.equations[2]
        assert found.after.startswith(f"$\\sigma$ is {central} with central convection and "
                                      f"{biased} with an upwind-biased scheme.")
        limited = section(me.Options(time_scheme=scheme, convection="koren"), "Time stepping")
        assert limited.after.startswith(f"$\\sigma$ is {biased} with an upwind-biased scheme, "
                                        f"as here, and {central} with central convection.")


def test_the_time_stepping_notes_follow_the_models():
    viscous = section(me.Options(viscosity="bingham"), "Time stepping").after
    assert "1.2 times the largest viscosity" in viscous
    assert "1.2 times" not in section(me.Options(viscosity="bingham", time_scheme="rk3"),
                                      "Time stepping").after
    dense = section(me.Options(density="prescribed", time_scheme="ab2"), "Time stepping")
    assert "Dodd & Ferrante" in dense.after
    assert "Dodd" not in section(me.Options(density="prescribed", time_scheme="euler"),
                                 "Time stepping").after


@pytest.mark.parametrize("scheme, text", [
    ("rk3cn", ""), ("euler", " Euler steps it in time."), ("ab2", " AB2 steps it in time."),
    ("rk3", " RK3 steps it in time."),
])
def test_the_summary_names_a_time_scheme_but_the_default(scheme, text):
    assert me.summary(me.Options(time_scheme=scheme)) == me.summary(me.Options()) + text


# ── the density ──────────────────────────────────────────────────────────────

def test_the_density_follows_the_scalar_only_where_there_is_one_that_does_not_push():
    assert set(me.choices("density", me.Options())) == {"constant", "prescribed"}
    assert set(me.choices("density", me.Options(scalar=True))) == set(me.DENSITIES)
    assert set(me.choices("density", me.Options(scalar=True, buoyancy=True))) == {"constant"}
    assert me.normalise(me.Options(density="scalar")).density == "constant"


@pytest.mark.parametrize("model, equation, symbol", [
    ("prescribed", r"\rho = f_\rho(x, y, t)",
     me.Symbol(r"f_\rho(x, y, t)", "density the model prescribes", "PrescribedDensity.f")),
    ("scalar", r"\rho = f_\rho(c)",
     me.Symbol(r"f_\rho(c)", "density as a function of the scalar", "ScalarDensity.f")),
])
@pytest.mark.parametrize("viscosity", ["constant", "bingham"])
def test_a_varying_density_divides_the_forces(model, equation, symbol, viscosity):
    options = me.Options(scalar=True, density=model, viscosity=viscosity)
    balance = section(options, "Mass and momentum")
    viscous = (r"\nu \nabla^2 \mathbf{u}" if viscosity == "constant"
               else r"\nabla \cdot [2 \nu\, \mathbf{S}(\mathbf{u})]")
    assert balance.equations[1].endswith(
        rf"= \frac{{1}}{{\rho}} \left(-\nabla p + {viscous}\right)")
    assert balance.equations[-1] == equation
    assert {me.SYMBOL_RHO, symbol} <= set(balance.symbols)
    assert me.SYMBOL_RHO.julia == "WithDensity.model"
    assert "`WithDensity(problem, " in balance.after


def test_a_density_the_scalar_carries_obeys_the_mass_balance():
    after = section(me.Options(scalar=True, density="scalar"), "Mass and momentum").after
    assert r"$\partial \rho / \partial t + \mathbf{u} \cdot \nabla \rho = 0$" in after
    prescribed = section(me.Options(density="prescribed"), "Mass and momentum").after
    assert "conserves no mass unless the flow runs along its contours" in prescribed


@pytest.mark.parametrize("options, text", [
    (me.Options(density="prescribed"), " Its density is prescribed in space and time."),
    (me.Options(scalar=True, density="scalar"),
     " Its density is a function of the scalar, which carries it."),
])
def test_the_summary_names_the_density(options, text):
    assert me.summary(options).endswith(text)


def test_the_assumptions_follow_the_density():
    found = me.assumptions(me.Options(density="prescribed"))
    assert found[0] == "The fluid is incompressible and Newtonian, with a constant viscosity."
    assert "reference density" in found[2]
    assert "The density varies in space and time, but not with the flow." in found
    found = me.assumptions(me.Options(scalar=True, density="scalar", viscosity="power_law"))
    assert found[0] == "The fluid is incompressible."
    assert "The density follows the scalar at each point, at once." in found
    assert not any("passive" in text for text in found)


# ── the scalar ───────────────────────────────────────────────────────────────

def test_a_scalar_is_periodic_where_the_flow_is_and_only_there():
    for options in setups():
        for side in me.SIDES:
            if options.scalar:
                assert (options.scalar_condition(side) == "periodic") == (
                    options.condition(side) == "periodic")
    assert me.choices("scalar_south", me.Options()) is None
    assert me.choices("source", me.Options()) is None
    assert set(me.choices("scalar_south", me.Options(scalar=True))) == {"dirichlet", "neumann"}
    assert set(me.choices("scalar_east", me.Options(scalar=True, east="periodic"))) == {"periodic"}


def test_the_scalar_is_carried_by_the_flow_and_diffuses():
    options = me.Options(scalar=True)
    titles = [found.title for found in me.sections(options)]
    assert titles == ["Mass and momentum", "Scalar transport", "Initial condition",
                      "Boundary conditions", "Scalar boundary conditions", "Lid speed",
                      "Discretization", "Convection", "Time stepping"]
    (equation,) = section(options, "Scalar transport").equations
    assert equation == (r"\frac{\partial c}{\partial t} + \nabla \cdot (\mathbf{u}\, c) "
                        r"= \kappa \nabla^2 c")
    assert section(me.Options(scalar=True, source=True), "Scalar transport").equations[0].endswith(
        r"\kappa \nabla^2 c + s(x, y, t)")
    assert "Scalar transport" not in [found.title for found in me.sections(me.Options())]


def test_the_scalar_starts_at_zero_or_at_its_initial_value():
    assert section(me.Options(scalar=True), "Initial condition").equations[1] == "c(x, y, 0) = 0"
    started = section(me.Options(scalar=True, initial=True), "Initial condition")
    assert started.equations[1] == "c(x, y, 0) = c_0(x, y)"
    assert [symbol.julia for symbol in started.symbols] == ["Scalar:initial"]
    assert len(section(me.Options(), "Initial condition").equations) == 1


@pytest.mark.parametrize("side, condition, expected", [
    ("south", "dirichlet", r"c = c_{\mathrm{S}}(x, t) \qquad \mathrm{at}\ y = 0"),
    ("east", "dirichlet", r"c = c_{\mathrm{E}}(y, t) \qquad \mathrm{at}\ x = L_x"),
    # Along the outward normal: toward decreasing y on the south side, increasing on the north
    ("south", "neumann", r"-\frac{\partial c}{\partial y} = q_{\mathrm{S}}(x, t) "
     r"\qquad \mathrm{at}\ y = 0"),
    ("north", "neumann", r"\frac{\partial c}{\partial y} = q_{\mathrm{N}}(x, t) "
     r"\qquad \mathrm{at}\ y = L_y"),
    ("west", "neumann", r"-\frac{\partial c}{\partial x} = q_{\mathrm{W}}(y, t) "
     r"\qquad \mathrm{at}\ x = 0"),
    ("east", "neumann", r"\frac{\partial c}{\partial x} = q_{\mathrm{E}}(y, t) "
     r"\qquad \mathrm{at}\ x = L_x"),
])
def test_each_scalar_condition_holds_on_its_side(side, condition, expected):
    options = me.Options(scalar=True, **{f"scalar_{side}": condition})
    assert expected in section(options, "Scalar boundary conditions").equations


def test_a_periodic_scalar_gives_one_equation_for_the_pair():
    options = me.normalise(me.Options(east="periodic", scalar=True))
    equations = section(options, "Scalar boundary conditions").equations
    assert len(equations) == 3
    assert "c(0, y, t) = c(L_x, y, t)" in equations


def test_the_scalar_symbols_name_the_package_keywords_and_fields():
    options = me.Options(scalar=True, source=True, initial=True, scalar_west="neumann")
    references = {symbol.tex: symbol.julia for symbol in me.symbols(options)}
    assert references["c"] == "WithScalars.scalars"
    assert references[r"\kappa"] == "Scalar:diffusivity"
    assert references["s(x, y, t)"] == "Scalar:source"
    assert references[r"c_{\mathrm{S}}"] == "Dirichlet.value"
    assert references[r"q_{\mathrm{W}}"] == "Neumann.derivative"


def test_the_varying_data_of_the_scalar_follows_its_conditions():
    text = section(me.Options(scalar=True), "Scalar boundary conditions").text
    assert "`Dirichlet((s, t) -> c)`" in text and "Neumann((s, t)" not in text
    mixed = section(me.Options(scalar=True, scalar_east="neumann"), "Scalar boundary conditions")
    assert "`Dirichlet((s, t) -> c)` and `Neumann((s, t) -> q)`" in mixed.text
    periodic = me.normalise(me.Options(south="periodic", east="periodic", scalar=True))
    assert "may vary" not in section(periodic, "Scalar boundary conditions").text


@pytest.mark.parametrize("options, text", [
    (me.Options(scalar=True), "It carries a scalar, set by its value on the south, east, north "
                              "and west sides."),
    (me.Options(scalar=True, scalar_east="neumann", source=True),
     "It carries a scalar, set by its value on the south, north and west sides and by its "
     "normal derivative on the east side, with a source."),
    (me.Options(south="periodic", east="periodic", scalar=True, initial=True),
     "It carries a scalar, periodic with the flow, with an initial value of its own."),
])
def test_the_summary_names_the_scalar(options, text):
    assert me.summary(options).endswith(" " + text)


def test_the_buoyancy_of_the_scalar_pushes_the_flow():
    options = me.Options(scalar=True, buoyancy=True)
    momentum = section(options, "Mass and momentum").equations[1]
    assert momentum.endswith(r"\nu \nabla^2 \mathbf{u} - \beta\, (c - c_{\mathrm{ref}})\, "
                             r"\mathbf{g}")
    assert section(me.Options(scalar=True), "Mass and momentum").equations[1].endswith(
        r"\nu \nabla^2 \mathbf{u}")
    assert "It pushes the flow by its buoyancy" in section(options, "Scalar transport").text
    assert me.choices("buoyancy", me.Options()) is None
    assert me.choices("buoyancy", me.Options(scalar=True)) is me.BOOLEAN


def test_the_buoyancy_symbols_name_the_keywords_of_buoyancy():
    references = {symbol.tex: symbol.julia
                  for symbol in me.symbols(me.Options(scalar=True, buoyancy=True))}
    assert references[r"\beta"] == "Buoyancy:expansion"
    assert references[r"c_{\mathrm{ref}}"] == "Buoyancy:reference"
    assert references[r"\mathbf{g} = (g_x, g_y)"] == "Buoyancy:gravity"
    # The scalar appears first in the momentum balance, which it pushes
    assert me.used_in(me.Options(scalar=True, buoyancy=True))["c"][:2] == [1, 2]
    assert r"\beta" not in {symbol.tex for symbol in me.symbols(me.Options(scalar=True))}


def test_the_buoyancy_names_its_defaults_and_the_problems_that_use_it():
    after = section(me.Options(scalar=True, buoyancy=True), "Mass and momentum").after
    assert "$\\beta = 1$, $\\mathbf{g} = (0, -1)$ and $c_{\\mathrm{ref}} = 0$" in after
    assert "`DifferentiallyHeatedCavity` and `RayleighBenard`" in after


def test_the_summary_and_assumptions_name_the_buoyancy():
    options = me.Options(scalar=True, buoyancy=True)
    assert me.summary(options).endswith(" The scalar pushes the flow by its buoyancy.")
    found = me.assumptions(options)
    assert "The density varies with the scalar, linearly and only in the weight: the "\
           "Boussinesq approximation." in found
    assert not any("passive" in text or "constant density" in text for text in found)
    assert "no body force acts on it but the buoyancy of the scalar" in found[1]


def test_the_assumptions_say_the_scalar_is_passive():
    assert "The scalar is passive: it does not act on the flow." in me.assumptions(
        me.Options(scalar=True))
    assert not any("scalar" in text for text in me.assumptions(me.Options()))


# ── the second scalar ────────────────────────────────────────────────────────

def second_scalars():
    """Every second scalar, with and without each buoyancy, beside a first all Dirichlet in
    a flow of each kind of periodic sides."""
    names = [f"second_scalar_{side}" for side in me.SIDES] + ["second_scalar_buoyancy",
                                                               "buoyancy"]
    values = product(*[("dirichlet", "neumann")] * 4, (False, True), (False, True))
    return list(dict.fromkeys(
        me.normalise(me.Options(scalar=True, second_scalar=True, **flow, **dict(zip(names, chosen))))
        for chosen in values for flow in PERIODIC))


def test_a_second_scalar_comes_with_the_first_and_is_periodic_where_the_flow_is():
    assert me.choices("second_scalar", me.Options()) is None
    assert me.choices("second_scalar", me.Options(scalar=True)) is me.BOOLEAN
    assert me.choices("second_scalar_south", me.Options(scalar=True)) is None
    assert me.choices("second_scalar_buoyancy", me.Options(scalar=True)) is None
    two = me.Options(scalar=True, second_scalar=True)
    assert set(me.choices("second_scalar_south", two)) == {"dirichlet", "neumann"}
    assert me.choices("second_scalar_buoyancy", two) is me.BOOLEAN
    assert set(me.choices("second_scalar_east", replace(two, east="periodic"))) == {"periodic"}
    # Every second scalar, by its four sides and the two buoyancies, in a cavity; by the two
    # sides that are not periodic in each channel; and alone where all four are
    found = second_scalars()
    assert len(found) == (16 + 4 + 4 + 1) * 4
    for options in found:
        for side in me.SIDES:
            assert (options.second_scalar_condition(side) == "periodic") == (
                options.condition(side) == "periodic")
    # A scalar without its second has none of the second's options, which keep their defaults
    assert me.normalise(replace(two, scalar=False)) == me.Options()
    assert me.normalise(replace(two, second_scalar=False, second_scalar_east="neumann",
                                second_scalar_buoyancy=True)) == me.Options(scalar=True)


def test_every_second_scalar_comes_back_from_its_address_and_its_file():
    for options in second_scalars():
        assert me.normalise(me.Options(**me.from_query(me.to_query(options)))) == options
        assert me.from_config(me.to_config(options)) == options
    options = me.Options(scalar=True, second_scalar=True, second_scalar_east="neumann",
                         second_scalar_buoyancy=True)
    assert me.to_query(options) == {"scalar": "yes", "second_scalar": "yes",
                                    "second_scalar_east": "neumann",
                                    "second_scalar_buoyancy": "yes"}


def test_every_second_scalar_has_well_formed_equations_for_each_side():
    for options in second_scalars():
        equations = section(options, "Scalar boundary conditions").equations
        assert all(balanced(equation) for equation in equations)
        periodic = sum(options.condition(side) == "periodic" for side in me.SIDES) // 2
        assert len(equations) == 2 * (4 - periodic)
        for found in me.sections(options):
            for text in (found.text, found.after):
                assert all(balanced(tex) for tex in inline_math(text))


def test_the_second_scalar_is_carried_by_the_flow_and_diffuses():
    options = me.Options(scalar=True, second_scalar=True)
    assert section(options, "Scalar transport").equations == (
        r"\frac{\partial c}{\partial t} + \nabla \cdot (\mathbf{u}\, c) = \kappa_c \nabla^2 c",
        r"\frac{\partial T}{\partial t} + \nabla \cdot (\mathbf{u}\, T) = \kappa_T \nabla^2 T")
    with_source = section(replace(options, source=True), "Scalar transport").equations
    assert with_source[0].endswith(r"\kappa_c \nabla^2 c + s(x, y, t)")
    assert with_source[1].endswith(r"\kappa_T \nabla^2 T")
    text = section(options, "Scalar transport").text
    assert text.startswith("Two scalars, $c$ and $T$,")
    assert text.endswith(" Both are passive: the flow is the same with them or without.")
    initial = section(options, "Initial condition")
    assert initial.equations[1:] == ("c(x, y, 0) = 0", "T(x, y, 0) = 0")
    assert "Both scalars start at zero" in initial.text


@pytest.mark.parametrize("side, condition, expected", [
    ("south", "dirichlet", r"T = T_{\mathrm{S}}(x, t) \qquad \mathrm{at}\ y = 0"),
    ("east", "neumann", r"\frac{\partial T}{\partial x} = q_{T,\mathrm{E}}(y, t) "
     r"\qquad \mathrm{at}\ x = L_x"),
    ("west", "neumann", r"-\frac{\partial T}{\partial x} = q_{T,\mathrm{W}}(y, t) "
     r"\qquad \mathrm{at}\ x = 0"),
])
def test_each_condition_of_the_second_scalar_holds_on_its_side(side, condition, expected):
    options = me.Options(scalar=True, second_scalar=True, scalar_west="neumann",
                         **{f"second_scalar_{side}": condition})
    equations = section(options, "Scalar boundary conditions").equations
    assert expected in equations
    # Beside a second scalar's, the first's fluxes are named by the scalar too
    assert (r"-\frac{\partial c}{\partial x} = q_{c,\mathrm{W}}(y, t) "
            r"\qquad \mathrm{at}\ x = 0") in equations
    periodic = me.normalise(me.Options(east="periodic", scalar=True, second_scalar=True))
    assert "T(0, y, t) = T(L_x, y, t)" in section(periodic, "Scalar boundary conditions").equations


def test_the_second_scalar_symbols_name_the_package_keywords_and_fields():
    options = me.Options(scalar=True, second_scalar=True, buoyancy=True,
                         second_scalar_buoyancy=True, second_scalar_north="neumann")
    references = {symbol.tex: symbol.julia for symbol in me.symbols(options)}
    assert references["c"] == references["T"] == "WithScalars.scalars"
    assert references[r"\kappa_c"] == references[r"\kappa_T"] == "Scalar:diffusivity"
    assert references[r"\beta_c"] == references[r"\beta_T"] == "Buoyancy:expansion"
    assert references[r"c_{\mathrm{ref}}"] == references[r"T_{\mathrm{ref}}"] == \
        "Buoyancy:reference"
    assert references[r"T_{\mathrm{S}}"] == "Dirichlet.value"
    assert references[r"q_{T,\mathrm{N}}"] == "Neumann.derivative"
    # One scalar keeps its plain names
    assert {r"\kappa", r"\beta"} <= {symbol.tex for symbol in me.symbols(
        me.Options(scalar=True, buoyancy=True))}


@pytest.mark.parametrize("buoyant, force", [
    ({"buoyancy": True}, r" - \beta_c\, (c - c_{\mathrm{ref}})\, \mathbf{g}"),
    ({"second_scalar_buoyancy": True}, r" - \beta_T\, (T - T_{\mathrm{ref}})\, \mathbf{g}"),
    ({"buoyancy": True, "second_scalar_buoyancy": True},
     r" - \beta_c\, (c - c_{\mathrm{ref}})\, \mathbf{g} - \beta_T\, (T - T_{\mathrm{ref}})\, "
     r"\mathbf{g}"),
])
def test_each_buoyant_scalar_pushes_the_flow(buoyant, force):
    options = me.Options(scalar=True, second_scalar=True, **buoyant)
    momentum = section(options, "Mass and momentum").equations[1]
    assert momentum.endswith(r"\nu \nabla^2 \mathbf{u}" + force)
    # A buoyant scalar keeps the density constant, but for its weight
    assert me.choices("density", options) == {"constant": me.DENSITIES["constant"]}


@pytest.mark.parametrize("buoyant, summary, body_force, passive", [
    ({}, "", "no body force acts on it.", "Both scalars are passive: they do not act on the flow."),
    ({"second_scalar_buoyancy": True}, " $T$ pushes the flow by its buoyancy.",
     "but the buoyancy of $T$.", "$c$ is passive: it does not act on the flow."),
    ({"buoyancy": True, "second_scalar_buoyancy": True}, " Both push the flow by their buoyancy.",
     "but the buoyancy of the scalars.", None),
])
def test_the_summary_and_assumptions_name_both_scalars(buoyant, summary, body_force, passive):
    options = me.Options(scalar=True, second_scalar=True, scalar_east="neumann", **buoyant)
    assert me.summary(options).endswith(
        " It carries a scalar $c$, set by its value on the south, north and west sides and by "
        "its normal derivative on the east side, and a second scalar $T$, set by its value on "
        "the south, east, north and west sides." + summary)
    found = me.assumptions(options)
    assert found[1].endswith(body_force)
    assert (passive in found) if passive else not any("passive" in text for text in found)
    assert "The diffusivities of the scalars are constant." in found


def test_with_two_scalars_the_density_model_reads_c():
    options = me.Options(scalar=True, second_scalar=True, density="scalar")
    assert me.summary(options).endswith(" Its density is a function of $c$, which carries it.")
    found = me.assumptions(options)
    assert "The density follows $c$ at each point, at once." in found
    assert "$T$ is passive: it does not act on the flow." in found


# ── the package's problems ───────────────────────────────────────────────────

def test_a_problem_of_the_package_sets_all_but_its_discretization():
    assert me.choices("problem", me.Options()) == me.PROBLEMS
    for variant in PROBLEM_VARIANTS:
        options = me.Options(**variant)
        shown = {name for name in me.OPTION_NAMES if me.choices(name, options) is not None}
        own = ({"inlet"} if options.problem == "step" else
               {"periodic"} if options.problem == "rayleigh_benard" else
               {"ends", "viscosity"} if options.problem == "heated_cavity" else
               {"viscosity"} if options.problem in me.TURBULENT_PROBLEMS else
               {"periodic", "two_fluids", "interface"} if options.problem == "static_drop" else
               {"interface"} if options.immiscible else set())
        assert shown == {"problem", *own, "discretization", "convection", "time_scheme",
                         "x_spacing", "y_spacing"}
    # What the cavity's sidebar had goes back to its defaults, and comes back with the cavity
    picked = me.Options(problem="step", north="free_slip", scalar=True, viscosity="bingham",
                        periodic=True, x_spacing="both")
    assert me.normalise(picked) == me.Options(problem="step", x_spacing="both")
    assert me.choices("inlet", me.Options()) is None
    assert me.choices("periodic", me.Options(problem="step")) is None


def test_each_problem_comes_back_from_its_address_and_its_file():
    for options in problem_setups():
        assert me.normalise(me.Options(**me.from_query(me.to_query(options)))) == options
        assert me.from_config(me.to_config(options)) == options
    # The block takes RK3, not the default RK3CN
    assert me.to_query(me.Options(problem="step", inlet=True)) == {
        "problem": "step", "inlet": "yes", "time_scheme": "rk3"}
    # A setup file from before the problems were offered opens as the cavity it names
    old = json.loads(me.to_config(me.Options(north="free_slip")))
    for name in ("problem", "inlet", "periodic"):
        del old["setup"][name]
    assert me.from_config(json.dumps(old)) == me.Options(north="free_slip")


def test_each_problem_takes_the_sides_of_its_type():
    step = me.Options(problem="step")
    assert [step.condition(side) for side in me.SIDES] == ["no_slip", "outflow", "no_slip",
                                                          "inflow"]
    assert not step.lid and not step.cavity_walls
    for variant in ({"problem": "heated_cavity"}, {"problem": "rayleigh_benard"}):
        options = me.Options(**variant)
        assert {options.condition(side) for side in me.SIDES} == {"no_slip"}
        assert options.cavity_walls and not options.lid
    layer = me.Options(problem="rayleigh_benard", periodic=True)
    assert [layer.condition(side) for side in me.SIDES] == ["no_slip", "periodic", "no_slip",
                                                           "periodic"]
    assert not layer.cavity_walls


def test_no_problem_is_within_mac4_and_blocks_and_turbulence_are_within_mac2_alone():
    for variant in PROBLEM_VARIANTS:
        assert me.unsupported(me.Options(discretization="mac4", **variant))
        assert not me.unsupported(me.Options(**variant))
        dgsem = me.unsupported(me.Options(discretization="dgsem", **variant))
        assert dgsem == (["The DGSEM takes no solid blocks, which MAC2 alone takes."]
                         * me.Options(**variant).blocks
                         + ["The DGSEM takes no turbulence model, which MAC2 alone takes."]
                         * me.Options(**variant).turbulent
                         + ["The DGSEM carries no phase field, which MAC2 alone carries."]
                         * me.normalise(me.Options(**variant)).phase
                         + ["The DGSEM tracks no volume fraction, which MAC2 alone tracks."]
                         * me.normalise(me.Options(**variant)).vof
                         + ["The DGSEM carries no level set, which MAC2 alone carries."]
                         * me.normalise(me.Options(**variant)).level_set
                         # A model that resolves the channel's sublayer clusters its cells
                         + ["The DGSEM has uniform elements only."]
                         * (variant.get("viscosity") in me.RESOLVING_MODELS))
    assert me.unsupported(me.Options(problem="heated_cavity", discretization="mac4")) == [
        "MAC4 carries no scalar."]
    assert me.unsupported(me.Options(problem="step", discretization="mac4")) == [
        "MAC4 imposes the cavity's walls only."]


def test_a_phase_field_obeys_the_cahn_hilliard_equation_and_pulls_on_the_flow():
    drop = me.Options(problem="static_drop")
    assert [found.title for found in me.sections(drop)] == [
        "Mass and momentum", "Phase field", "Initial condition", "Boundary conditions",
        "Phase field boundary conditions", "Discretization", "Convection", "Time stepping",
        "Stepping the phase field"]
    momentum = section(drop, "Mass and momentum")
    assert momentum.equations[1].endswith(r"\nu \nabla^2 \mathbf{u} + \mu_c \nabla \phi")
    assert "equation (3)" in momentum.text
    phase = section(drop, "Phase field")
    assert phase.equations == (
        r"\frac{\partial \phi}{\partial t} + \nabla \cdot (\mathbf{u}\, \phi) = M \nabla^2 \mu_c",
        r"\mu_c = \frac{\lambda}{\varepsilon^2} (\phi^3 - \phi) - \lambda \nabla^2 \phi",
        r"\lambda = \frac{3 \sigma \varepsilon}{2 \sqrt{2}}")
    assert "Laplace's law" in phase.after
    references = {symbol.tex: symbol.julia for symbol in me.symbols(drop)}
    assert references["M"] == "StaticDrop:mobility"
    assert references[r"\varepsilon"] == "StaticDrop:width"
    assert references[r"\sigma"] == "StaticDrop:tension"
    assert references[r"\phi"] == "StaticDrop.scalars"
    # The pressure increment and the safety factor give phi and sigma up
    stepping = section(drop, "Time stepping")
    assert r"\nabla^2 \delta p" in stepping.equations[1]
    assert r"\Delta t = C\," in stepping.equations[-1]
    assert r"\sigma" not in " ".join(stepping.equations)
    assert "second order" in section(drop, "Stepping the phase field").text


def test_two_fluids_have_a_density_and_viscosity_linear_in_the_phase_field():
    for options in (me.Options(problem="static_drop", two_fluids=True),
                    me.Options(problem="rising_bubble"), me.Options(problem="rayleigh_taylor")):
        assert options.fluids
        momentum = section(options, "Mass and momentum")
        assert r"\frac{1}{\rho} \left(-\nabla p" in momentum.equations[1]
        assert r"- \mathbf{J} \cdot \nabla \mathbf{u}\right)" in momentum.equations[1]
        assert momentum.equations[4] == r"\mathbf{J} = -\frac{\rho_1 - \rho_2}{2}\, M \nabla \mu_c"
        assert "Dong & Shen (2012)" in momentum.text
        references = {symbol.tex: symbol.julia for symbol in me.symbols(options)}
        assert references[r"\rho_1, \rho_2"] == "TwoFluids:densities"
        assert "Dodd & Ferrante" in section(options, "Time stepping").after
    assert section(me.Options(problem="rising_bubble"), "Mass and momentum").equations[1].endswith(
        r" - g\, \mathbf{e}_y")
    assert not me.Options(problem="static_drop").fluids
    assert not me.Options(problem="capillary_wave").fluids


def test_each_phase_field_problem_has_the_sides_of_its_type():
    sides = {"static_drop": ("no_slip",) * 4,
             "capillary_wave": ("free_slip", "periodic", "free_slip", "periodic"),
             "rising_bubble": ("no_slip", "free_slip", "no_slip", "free_slip"),
             "rayleigh_taylor": ("no_slip", "periodic", "no_slip", "periodic")}
    for problem, expected in sides.items():
        options = me.Options(problem=problem)
        assert tuple(options.condition(side) for side in me.SIDES) == expected
    periodic = me.Options(problem="static_drop", periodic=True)
    assert {periodic.condition(side) for side in me.SIDES} == {"periodic"}
    assert "Neumann()" not in section(periodic, "Phase field boundary conditions").text
    assert me.choices("two_fluids", me.Options()) is None
    assert me.choices("two_fluids", me.Options(problem="static_drop")) == me.BOOLEAN
    for name in ("mac4", "dgsem"):
        reasons = me.unsupported(me.Options(problem="capillary_wave", discretization=name))
        assert any("carries no phase field" in reason for reason in reasons)
        assert "Stepping the phase field" not in [
            found.title for found in me.sections(me.Options(problem="static_drop",
                                                            discretization=name))]


def test_a_volume_fraction_carries_a_sharp_interface_and_its_surface_tension():
    drop = me.Options(problem="static_drop", interface="vof")
    assert [found.title for found in me.sections(drop)] == [
        "Mass and momentum", "Volume fraction", "Initial condition", "Boundary conditions",
        "Volume fraction boundary conditions", "Discretization", "Convection", "Time stepping",
        "Tracking the volume fraction"]
    momentum = section(drop, "Mass and momentum")
    assert momentum.equations[1].endswith(r"\nu \nabla^2 \mathbf{u} + \sigma \kappa \nabla c")
    fraction = section(drop, "Volume fraction")
    assert fraction.equations == (
        r"\frac{\partial c}{\partial t} + \nabla \cdot (\mathbf{u}\, c) = 0",
        r"\kappa = -\nabla \cdot \frac{\nabla c}{|\nabla c|}")
    assert "Laplace's law" in fraction.after and "Francois et al. (2006)" in fraction.after
    references = {symbol.tex: symbol.julia for symbol in me.symbols(drop)}
    assert references["c"] == "StaticDrop.scalars"
    assert references[r"\sigma"] == "StaticDrop:tension"
    tracking = section(drop, "Tracking the volume fraction")
    assert "Weymouth & Yue's (2010)" in tracking.text
    assert "Popinet's (2009) height functions" in tracking.after
    assert "Basilisk" not in tracking.after
    assert "MAC2 moves it geometrically" in section(drop, "Convection").after
    # Two fluids: the density follows the smoothed fraction and the viscosity is harmonic
    two = me.Options(problem="rising_bubble", interface="vof")
    assert (r"\rho = \rho_2 + (\rho_1 - \rho_2)\, \bar{c}, \quad \frac{1}{\mu} = "
            r"\frac{c}{\mu_1} + \frac{1 - c}{\mu_2}") in section(two, "Mass and momentum").equations
    assert r"\mathbf{J}" not in " ".join(section(two, "Mass and momentum").equations)
    assert "Basilisk" in section(two, "Tracking the volume fraction").after
    assert "Dodd & Ferrante" not in section(two, "Time stepping").after
    # A volume fraction takes uniform square cells on MAC2 alone
    assert me.choices("x_spacing", drop) == {"uniform": me.SPACINGS["x"]["uniform"]}
    assert me.unsupported(replace(drop, discretization="dgsem")) == [
        "The DGSEM tracks no volume fraction, which MAC2 alone tracks."]


def test_the_dam_break_is_a_volume_fraction_in_a_walled_tank():
    dam = me.normalise(me.Options(problem="dam_break"))
    assert dam.vof and dam.fluids and not dam.phase
    assert me.choices("interface", dam) == {key: me.INTERFACES[key] for key in ("vof", "level_set")}
    assert {dam.condition(side) for side in me.SIDES} == {"no_slip"}
    momentum = section(dam, "Mass and momentum")
    assert momentum.equations[1].endswith(r" - \mathbf{e}_y")
    assert "Martin & Moyce (1952)" in momentum.after
    references = {symbol.tex: symbol.julia for symbol in me.symbols(dam)}
    assert references[r"\hat{\rho}_1, \hat{\rho}_2"] == "DamBreak:ρ"
    assert references["L"] == "DamBreak:length" and references["H"] == "DamBreak:height"
    assert me.summary(dam).startswith("Martin & Moyce's (1952) dam break")


def test_a_conservative_level_set_carries_a_profile_that_a_reinitialization_keeps():
    drop = me.Options(problem="static_drop", interface="level_set")
    assert drop.level_set and drop.tracked and not drop.vof and not drop.phase
    assert [found.title for found in me.sections(drop)] == [
        "Mass and momentum", "Conservative level set", "Initial condition",
        "Boundary conditions", "Level set boundary conditions", "Discretization", "Convection",
        "Time stepping", "Tracking the level set"]
    momentum = section(drop, "Mass and momentum")
    assert momentum.equations[1].endswith(r"\nu \nabla^2 \mathbf{u} + \sigma \kappa \nabla \psi")
    assert momentum.text.endswith("capillary force $\\sigma \\kappa \\nabla \\psi$, equation (3).")
    level = section(drop, "Conservative level set")
    assert level.equations[0] == r"\frac{\partial \psi}{\partial t} + \nabla \cdot (\mathbf{u}\, \psi) = 0"
    assert "Olsson & Kreiss (2005)" in level.text and "Laplace's law" in level.after
    references = {symbol.tex: symbol.julia for symbol in me.symbols(drop)}
    assert references[r"\psi"] == "StaticDrop.scalars"
    assert references["w"] == "ConservativeLevelSet:width"
    assert references[r"\sigma"] == "StaticDrop:tension"
    assert section(drop, "Initial condition").equations[1].startswith(r"\psi(x, y, 0) = ")
    assert section(drop, "Level set boundary conditions").equations[0].startswith(
        r"\frac{\partial \psi}{\partial n} = 0")
    tracking = section(drop, "Tracking the level set")
    assert "Shu & Osher's" in tracking.text and "Desjardins" in tracking.after
    assert "settled" not in tracking.after
    assert "MAC2 carries it with van Leer fluxes of its own" in section(drop, "Convection").after
    assert "With a level set the step" in section(drop, "Time stepping").after
    assert "a conservative level set" in me.summary(drop)
    # Two fluids: the density linear and the viscosity harmonic in the clamped level set
    two = me.Options(problem="rising_bubble", interface="level_set")
    assert (r"\hat{\psi} = \max(0, \min(1, \psi))"
            in section(two, "Mass and momentum").equations[-1])
    assert "settled" in section(two, "Tracking the level set").after
    dam = me.normalise(me.Options(problem="dam_break", interface="level_set"))
    assert dam.level_set and "conservative level set" in me.summary(dam)
    # A level set takes uniform square cells on MAC2 alone
    assert me.choices("x_spacing", drop) == {"uniform": me.SPACINGS["x"]["uniform"]}
    assert me.unsupported(replace(drop, discretization="mac4")) == [
        "MAC4 carries no level set, which MAC2 alone carries."]
    assert me.choices("interface", me.Options(problem="capillary_wave")) == {
        "phase_field": me.INTERFACES["phase_field"]}


def test_the_step_enters_as_a_parabola_and_leaves_through_an_outflow():
    options = me.Options(problem="step")
    titles = [found.title for found in me.sections(options)]
    assert titles == ["Mass and momentum", "Initial condition", "Boundary conditions",
                      "Discretization", "Convection", "Time stepping"]
    momentum = section(options, "Mass and momentum")
    assert momentum.equations[2] == r"\nu = \frac{1}{\mathrm{Re}}"
    references = {symbol.tex: symbol.julia for symbol in me.symbols(options)}
    assert references[r"\mathrm{Re}"] == "BackwardFacingStep:Re"
    assert references["L"] == "BackwardFacingStep:L"
    assert r"L_{\mathrm{in}}" not in references and "B" not in references
    conditions = section(options, "Boundary conditions").equations
    assert (r"u = 24 \left(y - \frac{1}{2}\right) (1 - y), \quad v = 0 \qquad "
            r"\mathrm{at}\ x = 0,\ \frac{1}{2} < y < 1") in conditions
    assert conditions[1].endswith(r"p = 0 \qquad \mathrm{at}\ x = L")
    assert conditions[-1].endswith(r"\mathrm{at}\ x = 0,\ 0 < y < \frac{1}{2}")


def test_the_step_s_block_takes_the_explicit_time_schemes_on_uniform_cells():
    inlet = me.Options(problem="step", inlet=True)
    assert list(me.choices("time_scheme", inlet)) == ["rk3", "euler", "ab2"]
    assert me.choices("x_spacing", inlet) == me.choices("y_spacing", inlet) == {
        "uniform": "Uniform"}
    # A setup that had RK3CN or stretched cells falls back to RK3 on uniform cells
    picked = replace(inlet, time_scheme="rk3cn", x_spacing="both", y_spacing="south")
    assert me.normalise(picked) == replace(inlet, time_scheme="rk3")
    assert "with the explicit time schemes only" in section(inlet, "Boundary conditions").text
    assert list(me.choices("time_scheme", me.Options(problem="step"))) == list(me.TIME_SCHEMES)


def test_the_step_s_inlet_channel_ends_in_the_block_below_it():
    options = me.Options(problem="step", inlet=True)
    references = {symbol.tex: symbol.julia for symbol in me.symbols(options)}
    assert references[r"L_{\mathrm{in}}"] == "BackwardFacingStep:inlet"
    assert references["B"] == "BackwardFacingStep.blocks"
    conditions = section(options, "Boundary conditions")
    assert conditions.equations[1].endswith(r"\mathrm{at}\ x = L_{\mathrm{in}} + L")
    assert conditions.equations[-1] == (r"u = 0, \quad v = 0 \qquad \mathrm{on}\ \partial B, "
                                        r"\quad B = (0, L_{\mathrm{in}}) \times "
                                        r"\left(0, \frac{1}{2}\right)")
    assert "Erturk (2008)" in conditions.text


def test_the_turbulent_problems_take_their_turbulence_models():
    # The channel takes any of them, and the step the k-ε model alone, as the package's types do
    assert me.choices("viscosity", me.Options(problem="turbulent_channel")) == {
        model: me.VISCOSITIES[model] for model in me.TURBULENCE_MODELS}
    assert me.choices("viscosity", me.Options(problem="turbulent_step")) == {
        "k_epsilon": me.VISCOSITIES["k_epsilon"]}
    assert me.normalise(me.Options(problem="turbulent_step", viscosity="chien")).viscosity == (
        "k_epsilon")
    for problem in me.TURBULENT_PROBLEMS:
        options = me.Options(problem=problem)
        assert options.turbulent and me.normalise(options).viscosity == "k_epsilon"
        assert me.choices("density", options) is None
        titles = [found.title for found in me.sections(options)]
        assert titles[:6] == ["Mass and momentum", "Turbulence model", "Wall functions",
                              "Initial condition", "Boundary conditions",
                              "Turbulence boundary conditions"]
        assert titles[-1] == "Stepping k and ε"
        momentum = section(options, "Mass and momentum").equations
        assert r"\nabla \cdot [2 (\nu + \nu_t)\, \mathbf{S}(\mathbf{u})]" in momentum[1]
        assert "model = KEpsilon()" in section(options, "Mass and momentum").after
    assert me.choices("viscosity", me.Options(problem="step")) is None


def test_a_force_drives_the_turbulent_channel_between_two_walls():
    options = me.Options(problem="turbulent_channel")
    assert [options.condition(side) for side in me.SIDES] == ["no_slip", "periodic", "no_slip",
                                                             "periodic"]
    momentum = section(options, "Mass and momentum").equations
    assert momentum[1].endswith(r"\mathbf{S}(\mathbf{u})] + \mathbf{f}")
    assert momentum[3] == r"\nu = \frac{1}{\mathrm{Re}_\tau}, \quad \mathbf{f} = (1, 0)"
    references = {symbol.tex: symbol.julia for symbol in me.symbols(options)}
    assert references[r"\mathrm{Re}_\tau"] == "TurbulentChannel:Re_τ"
    assert references["L"] == "TurbulentChannel:L"
    assert references[r"\mathbf{f}"] == "IncompressibleCFD.forcing"
    initial = section(options, "Initial condition").equations
    assert initial[:2] == (
        r"\mathbf{u}(x, y, 0) = \left(\frac{8}{7}\, U (1 - |1 - y|)^{1/7}, 0\right)",
        r"U = \frac{\ln \mathrm{Re}_\tau}{0.41} + 5.2 - \frac{1}{0.41}")
    assert section(options, "Boundary conditions").equations == (
        r"u = 0, \quad v = 0 \qquad \mathrm{at}\ y = 0",
        r"\mathbf{u}(0, y, t) = \mathbf{u}(L, y, t), \quad p(0, y, t) = p(L, y, t)",
        r"u = 0, \quad v = 0 \qquad \mathrm{at}\ y = 2")
    assert section(options, "Turbulence boundary conditions").equations == (
        r"\frac{\partial k}{\partial y} = 0, \quad \frac{\partial \varepsilon}{\partial y} = 0 "
        r"\qquad \mathrm{at}\ y = 0",
        r"k(0, y, t) = k(L, y, t), \quad \varepsilon(0, y, t) = \varepsilon(L, y, t)",
        r"\frac{\partial k}{\partial y} = 0, \quad \frac{\partial \varepsilon}{\partial y} = 0 "
        r"\qquad \mathrm{at}\ y = 2")
    # RK3CN with it, on stretched cells too
    assert list(me.choices("time_scheme", options)) == list(me.TIME_SCHEMES)
    assert me.choices("y_spacing", options) == me.SPACINGS["y"]


def test_a_low_reynolds_number_model_s_turbulence_decays_away_in_the_laminar_cavity():
    # simulate's residual, the change of k and ε relative to their size, then stays up
    # until they underflow
    for options in LOW_RE:
        assert options.decaying
        assert section(options, "Stepping k and ε").after.endswith(
            "decay away at a steady rate, which keeps this up until they underflow, near "
            "$t = 400$: a run there goes up to a time `tend`.")
    # An inflow brings it in, the k-ε model's wall functions keep it up, and so does the
    # channel's shear
    for options in (me.Options(viscosity="chien", west="inflow", east="outflow"),
                    me.Options(viscosity="k_epsilon"),
                    me.Options(problem="turbulent_channel", viscosity="chien")):
        options = me.normalise(options)
        assert not options.decaying
        assert section(options, "Stepping k and ε").after.endswith("falls below `tol`.")


@pytest.mark.parametrize("model", me.RESOLVING_MODELS)
def test_a_model_that_resolves_the_sublayer_clusters_the_channel_s_cells_at_both_walls(model):
    # Its cells have to resolve the viscous sublayer at both walls
    options = me.normalise(me.Options(problem="turbulent_channel", viscosity=model))
    assert options.y_spacing == "both"
    assert me.choices("y_spacing", options) == {"both": me.SPACINGS["y"]["both"]}
    assert me.choices("x_spacing", options) == me.SPACINGS["x"]
    assert section(options, "Grid").equations[-1].startswith(r"s_y(\xi) = ")
    # The k-ε model's wall functions take any cells, and so does a low-Reynolds-number model
    # in the cavity
    assert me.choices("y_spacing", me.Options(problem="turbulent_channel")) == me.SPACINGS["y"]
    assert me.choices("y_spacing", me.Options(viscosity=model)) == me.SPACINGS["y"]


@pytest.mark.parametrize("model", me.LOW_RE_MODELS)
def test_the_turbulent_channel_takes_a_low_reynolds_number_model(model):
    options = me.Options(problem="turbulent_channel", viscosity=model, y_spacing="both")
    assert me.normalise(options) == options
    assert me.to_query(options) == {"problem": "turbulent_channel", "viscosity": model,
                                    "y_spacing": "both"}
    titles = [found.title for found in me.sections(options)]
    assert titles[:6] == ["Mass and momentum", "Turbulence model", "Damping functions",
                          "Initial condition", "Boundary conditions",
                          "Turbulence boundary conditions"]
    kind = me.TURBULENCE_TYPES[model]
    assert f"Its `model = {kind}()` is" in section(options, "Mass and momentum").after
    assert section(options, "Turbulence boundary conditions").equations == (
        r"k = 0, \quad \tilde{\varepsilon} = 0 \qquad \mathrm{at}\ y = 0",
        r"k(0, y, t) = k(L, y, t), \quad \tilde{\varepsilon}(0, y, t) = "
        r"\tilde{\varepsilon}(L, y, t)",
        r"k = 0, \quad \tilde{\varepsilon} = 0 \qquad \mathrm{at}\ y = 2")
    references = {symbol.tex: symbol.julia for symbol in me.symbols(options)}
    assert references[r"C_\mu"] == f"{kind}:Cμ"
    who = {"launder_sharma": "Launder & Sharma's", "chien": "Chien's"}[model]
    assert me.summary(options).endswith(f"closed by {who} low-Reynolds-number k-ε model. Its "
                                        "cells are uniform along $x$ and clustered toward both "
                                        "sides along $y$.")


@pytest.mark.parametrize("model, near, fields", [
    ("k_omega", "Wall treatment", ("k", r"\omega")),
    ("sst", "Wall treatment", ("k", r"\omega")),
    ("spalart_allmaras", "Model functions", (r"\tilde{\nu}",)),
])
def test_the_turbulent_channel_takes_a_k_omega_model_or_spalart_allmaras(model, near, fields):
    options = me.Options(problem="turbulent_channel", viscosity=model, y_spacing="both")
    assert me.normalise(options) == options
    titles = [found.title for found in me.sections(options)]
    assert titles[:6] == ["Mass and momentum", "Turbulence model", near, "Initial condition",
                          "Boundary conditions", "Turbulence boundary conditions"]
    # k, or ν̃, vanishes on the walls, which take no condition on ω
    wall = fields[0]
    periodic = r", \quad ".join(f"{f}(0, y, t) = {f}(L, y, t)" for f in fields)
    assert section(options, "Turbulence boundary conditions").equations == (
        rf"{wall} = 0 \qquad \mathrm{{at}}\ y = 0", periodic,
        rf"{wall} = 0 \qquad \mathrm{{at}}\ y = 2")
    kind = me.TURBULENCE_TYPES[model]
    references = {symbol.julia for symbol in me.symbols(options)}
    assert {f"{kind}:initial", f"{kind}:κ" if model != "k_omega" else f"{kind}:βstar"} <= references
    stepping = "Stepping ν̃" if model == "spalart_allmaras" else "Stepping k and ω"
    assert stepping in titles
    # Spalart–Allmaras has no k, whose isotropic part p takes up
    momentum = section(options, "Mass and momentum").after
    assert (r"$\frac{2}{3} k$" in momentum) == (model != "spalart_allmaras")


@pytest.mark.parametrize("model", me.K_OMEGA_MODELS)
def test_a_k_omega_model_holds_omega_at_its_sublayer_value_next_to_a_wall(model):
    options = me.normalise(me.Options(viscosity=model))
    treatment = section(options, "Wall treatment")
    beta = r"\beta_0" if model == "k_omega" else r"\beta_1"
    assert treatment.equations == (rf"\omega_p = \frac{{6 \nu}}{{{beta}\, y_p^2}}",)
    assert section(options, "Turbulence boundary conditions").equations[0] == (
        r"k = 0 \qquad \mathrm{at}\ y = 0")
    # Without a wall there is none to treat
    periodic = me.normalise(me.Options(viscosity=model, **dict.fromkeys(me.SIDES, "periodic")))
    assert "Wall treatment" not in [found.title for found in me.sections(periodic)]
    # SST's blending reads the distance to the nearest wall
    symbols = {symbol.tex for symbol in section(options, "Turbulence model").symbols}
    assert ("d" in symbols) == (model == "sst")


def test_spalart_allmaras_reads_the_distance_to_the_nearest_wall():
    options = me.normalise(me.Options(viscosity="spalart_allmaras"))
    functions = section(options, "Model functions")
    assert "d" in {symbol.tex for symbol in functions.symbols}
    assert section(options, "Turbulence boundary conditions").equations[0] == (
        r"\tilde{\nu} = 0 \qquad \mathrm{at}\ y = 0")
    # Far from every wall d is infinite: the functions stay, without the destruction
    periodic = me.normalise(me.Options(viscosity="spalart_allmaras",
                                       **dict.fromkeys(me.SIDES, "periodic")))
    assert section(periodic, "Model functions").after.startswith("Without a no-slip wall")


def test_the_turbulent_step_s_inflow_brings_turbulence_past_a_block():
    options = me.Options(problem="turbulent_step")
    assert [options.condition(side) for side in me.SIDES] == ["no_slip", "outflow", "no_slip",
                                                             "inflow"]
    references = {symbol.tex: symbol.julia for symbol in me.symbols(me.normalise(options))}
    assert references[r"\mathrm{Re}"] == "TurbulentBackwardStep:Re"
    assert references[r"L_{\mathrm{u}}"] == "TurbulentBackwardStep:upstream"
    assert references[r"L_{\mathrm{d}}"] == "TurbulentBackwardStep:downstream"
    assert references["B"] == "IncompressibleCFD.solids"
    assert references[r"\mathrm{Tu}"] == "TurbulentBackwardStep:Tu"
    assert references[r"r_\nu"] == "TurbulentBackwardStep:ratio"
    initial = section(options, "Initial condition").equations
    assert initial[-1] == (r"k_{\mathrm{in}} = \frac{3}{2} \mathrm{Tu}^2, \quad "
                           r"\varepsilon_{\mathrm{in}} = \frac{C_\mu k_{\mathrm{in}}^2}{r_\nu \nu}")
    conditions = section(options, "Boundary conditions").equations
    assert conditions[1].endswith(r"p = 0 \qquad \mathrm{at}\ x = L_{\mathrm{u}} + L_{\mathrm{d}}")
    assert r"u = 1, \quad v = 0 \qquad \mathrm{at}\ x = 0,\ 1 < y < 9" in conditions
    assert conditions[-1] == (r"u = 0, \quad v = 0 \qquad \mathrm{on}\ \partial B, \quad "
                              r"B = (0, L_{\mathrm{u}}) \times (0, 1)")
    turbulence = section(options, "Turbulence boundary conditions")
    assert turbulence.equations[-1] == (r"k = k_{\mathrm{in}}, \quad "
                                        r"\varepsilon = \varepsilon_{\mathrm{in}} \qquad "
                                        r"\mathrm{at}\ x = 0")
    assert "`TurbulentBackwardStep` gives" in turbulence.text
    assert "the block's sides among them" in turbulence.after
    # The block takes the explicit schemes, RK3 first, on uniform cells
    assert list(me.choices("time_scheme", options)) == ["rk3", "euler", "ab2"]
    assert me.choices("x_spacing", options) == {"uniform": "Uniform"}
    assert me.normalise(options).time_scheme == "rk3"
    # The package's example convects the velocity with VanLeer
    assert "`VanLeer()`" in section(options, "Convection").after
    assert "`VanLeer()`" not in section(replace(options, convection="van_leer"),
                                        "Convection").after

def test_the_heated_cavity_takes_a_model_that_resolves_the_sublayer_and_conducting_ends():
    heated = me.Options(problem="heated_cavity")
    assert list(me.choices("viscosity", heated)) == ["constant", *me.RESOLVING_MODELS]
    assert me.choices("ends", heated) == me.ENDS
    assert me.choices("ends", me.Options()) is None
    assert me.normalise(me.Options(ends="conducting")).ends == "insulated"
    # Betts & Bokhari's tall cavity, on cells clustered toward all four walls, with the step of
    # the package's example
    for model in me.RESOLVING_MODELS:
        options = me.normalise(me.Options(problem="heated_cavity", viscosity=model,
                                          time_scheme="ab2", x_spacing="uniform"))
        assert options.turbulent_convection and options.turbulent
        assert (options.time_scheme, options.x_spacing, options.y_spacing) == (
            "rk3cn", "both", "both")
    assert not me.normalise(heated).turbulent_convection


@pytest.mark.parametrize("model", me.RESOLVING_MODELS)
def test_the_turbulence_carries_heat_and_the_stratification_produces_it(model):
    options = me.normalise(me.Options(problem="heated_cavity", viscosity=model))
    transport = section(options, "Temperature transport")
    assert transport.equations[0] == (
        r"\frac{\partial T}{\partial t} + \nabla \cdot (\mathbf{u}\, T) = \nabla \cdot "
        r"\left[\left(\kappa + \frac{\nu_t}{\sigma_t}\right) \nabla T\right]")
    references = {symbol.tex: symbol.julia for symbol in me.symbols(options)}
    assert references[r"\sigma_t"] == "Scalar:turbulent_prandtl"
    assert references[r"\mathrm{Ra}"] == "DifferentiallyHeatedCavity:Ra"
    titles = [found.title for found in me.sections(options)]
    assert titles[:2] == ["Mass and momentum", "Turbulence model"]
    assert "Turbulence boundary conditions" in titles
    momentum = section(options, "Mass and momentum")
    assert momentum.equations[1].endswith(r"\nabla \cdot [2 (\nu + \nu_t)\, "
                                          r"\mathbf{S}(\mathbf{u})] + T\, \mathbf{e}_y")
    assert "`DifferentiallyHeatedCavity(Ra = 0.86e6, Pr = 0.71, H = 2180 / 76.2)`" in (
        momentum.after)
    # Spalart–Allmaras has no buoyancy term
    assert ("Buoyant production" in titles) == (model != "spalart_allmaras")
    if model == "spalart_allmaras":
        return
    production = section(options, "Buoyant production")
    assert production.equations[0] == (r"G = \nu_t B, \quad B = -\frac{1}{\sigma_t} "
                                       r"\frac{\partial T}{\partial y}")
    term = (r"\frac{\omega}{k} \left[(\alpha + 1)\, C_3 - 1\right] G"
            if model in me.K_OMEGA_MODELS else r"C_1 C_3 \frac{\tilde{\varepsilon}}{k} G")
    assert production.equations[1] == (rf"P_{{\mathrm{{b}}}} = {term}, \quad C_3 = \tanh "
                                       r"\frac{|v|}{|u|}")
    # The sides of the cavity are at x = 1 and y = H
    walls = section(options, "Turbulence boundary conditions").equations
    assert walls[1].endswith(r"\mathrm{at}\ x = 1") and walls[2].endswith(r"\mathrm{at}\ y = H")


@pytest.mark.parametrize("model", ["constant", "k_omega"])
def test_conducting_ends_hold_the_floor_and_the_ceiling_linear_between_the_walls(model):
    options = me.normalise(me.Options(problem="heated_cavity", viscosity=model,
                                      ends="conducting"))
    conditions = section(options, "Temperature boundary conditions")
    assert conditions.equations[0] == r"T = \frac{1}{2} - x \qquad \mathrm{at}\ y = 0"
    assert conditions.equations[2] == r"T = \frac{1}{2} - x \qquad \mathrm{at}\ y = H"
    assert "`ends = :conducting`" in conditions.text
    assert "south and north walls conduct heat" in me.summary(options)
    insulated = section(replace(options, ends="insulated"), "Temperature boundary conditions")
    assert insulated.equations[0] == r"\frac{\partial T}{\partial y} = 0 \qquad \mathrm{at}\ y = 0"


@pytest.mark.parametrize("variant, kind", [
    ({"problem": "heated_cavity"}, "DifferentiallyHeatedCavity"),
    ({"problem": "rayleigh_benard"}, "RayleighBenard"),
    ({"problem": "rayleigh_benard", "periodic": True}, "RayleighBenard"),
])
def test_the_buoyancy_of_the_temperature_drives_the_flow_in_free_fall_units(variant, kind):
    options = me.Options(**variant)
    titles = [found.title for found in me.sections(options)]
    assert titles[:5] == ["Mass and momentum", "Temperature transport", "Initial condition",
                          "Boundary conditions", "Temperature boundary conditions"]
    momentum = section(options, "Mass and momentum").equations
    assert momentum[1].endswith(r"\nu \nabla^2 \mathbf{u} + T\, \mathbf{e}_y")
    assert momentum[2] == r"\nu = \sqrt{\frac{\mathrm{Pr}}{\mathrm{Ra}}}"
    assert section(options, "Temperature transport").equations[1] == (
        r"\kappa = \frac{1}{\sqrt{\mathrm{Ra}\, \mathrm{Pr}}}")
    references = {symbol.tex: symbol.julia for symbol in me.symbols(options)}
    assert references[r"\mathrm{Ra}"] == f"{kind}:Ra"
    assert references[r"\mathrm{Pr}"] == f"{kind}:Pr"
    assert references["T"] == f"{kind}.scalars"
    assert references[r"\kappa"] == "Scalar:diffusivity"


def test_the_heated_cavity_is_hot_on_the_west_and_cold_on_the_east():
    options = me.Options(problem="heated_cavity")
    assert section(options, "Temperature boundary conditions").equations == (
        r"\frac{\partial T}{\partial y} = 0 \qquad \mathrm{at}\ y = 0",
        r"T = -\frac{1}{2} \qquad \mathrm{at}\ x = 1",
        r"\frac{\partial T}{\partial y} = 0 \qquad \mathrm{at}\ y = H",
        r"T = \frac{1}{2} \qquad \mathrm{at}\ x = 0")
    assert section(options, "Initial condition").equations[1] == "T(x, y, 0) = 0"
    assert {symbol.tex: symbol.julia for symbol in me.symbols(options)}["H"] == (
        "DifferentiallyHeatedCavity:H")


@pytest.mark.parametrize("periodic, wave, sides", [
    (False, r"\pi", 4),
    (True, r"2 \pi", 3),
])
def test_rayleigh_benard_starts_from_a_perturbed_conduction_profile(periodic, wave, sides):
    options = me.Options(problem="rayleigh_benard", periodic=periodic)
    initial = section(options, "Initial condition")
    assert initial.equations[1] == (rf"T(x, y, 0) = \frac{{1}}{{2}} - y + a \cos({wave} x / L) "
                                    r"\sin(\pi y)")
    assert [(symbol.tex, symbol.julia) for symbol in initial.symbols] == [
        ("a", "RayleighBenard:perturbation")]
    temperature = section(options, "Temperature boundary conditions").equations
    assert len(temperature) == len(section(options, "Boundary conditions").equations) == sides
    assert temperature[0] == r"T = \frac{1}{2} \qquad \mathrm{at}\ y = 0"
    assert ("T(0, y, t) = T(L, y, t)" in temperature) == periodic


@pytest.mark.parametrize("variant, x, y", [
    ({"problem": "step"}, r"x_i = L\, s_x", r"y_i = s_y"),
    ({"problem": "heated_cavity"}, r"x_i = s_x", r"y_i = H\, s_y"),
    ({"problem": "rayleigh_benard"}, r"x_i = L\, s_x", r"y_i = s_y"),
    ({"problem": "turbulent_channel"}, r"x_i = L\, s_x", r"y_i = 2\, s_y"),
])
def test_the_grid_of_a_problem_spans_its_own_rectangle(variant, x, y):
    grid = section(me.Options(x_spacing="both", y_spacing="mapped", **variant), "Grid")
    assert grid.equations[0].startswith(x)
    assert any(equation.startswith(y) for equation in grid.equations)
    assert not any("LidDrivenCavity" in symbol.julia for symbol in grid.symbols)


def test_the_summary_and_assumptions_name_the_problem():
    assert me.summary(me.Options(problem="step", inlet=True, discretization="dgsem")) == (
        "Gartling's (1990) backward-facing step: a parabolic inflow through the upper half of "
        "the west side passes a step of half the channel's height and leaves through an outflow "
        "on the east side. An inlet channel ahead of the step, its floor a solid block, carries "
        "the inflow to the step, as Erturk (2008) has it. The DGSEM discretizes it. RK3 steps "
        "it in time.")
    assert me.summary(me.Options(problem="rayleigh_benard", periodic=True)).startswith(
        "Rayleigh–Bénard convection in a layer periodic along $x$: its south wall is hot and its "
        "north wall cold, and the buoyancy")
    assert "The flow repeats along $x$ with the period $L$." in me.assumptions(
        me.Options(problem="rayleigh_benard", periodic=True))
    assert ("The density varies with the temperature, linearly and only in the weight: the "
            "Boussinesq approximation." in me.assumptions(me.Options(problem="heated_cavity")))
    assert not any("buoyancy" in text for text in me.assumptions(me.Options(problem="step")))
    assert me.summary(me.Options(problem="turbulent_step")) == (
        "Driver & Seegmiller's (1985) backward-facing step, as NASA's Turbulence Modeling "
        "Resource poses it: a turbulent inflow through the west side grows boundary layers "
        "along the channel's walls, passes a step and leaves through an outflow on the east "
        "side, closed by the k-ε model with wall functions. RK3 steps it in time.")
    channel = me.assumptions(me.Options(problem="turbulent_channel"))
    assert "The flow repeats along $x$ with the period $L$." in channel
    assert any(text.startswith("Next to a no-slip wall the mean flow follows the log law")
               for text in channel)
    assert ("The outflow lies far enough downstream to leave the flow ahead of it undisturbed."
            in me.assumptions(me.Options(problem="turbulent_step")))


# ── numbers and the symbol table ─────────────────────────────────────────────

def test_the_equations_of_a_setup_count_from_one_in_page_order():
    for options in me.EXAMPLES.values():
        numbers = [n for _, found in me.numbered(options) for n in found]
        assert numbers == list(range(1, len(numbers) + 1))


def test_each_symbol_is_used_in_the_equations_of_the_sections_that_declare_it():
    options = me.Options(ramp=True)
    where = me.used_in(options)
    assert where[r"U_{\mathrm{lid}}"] == [1, 2, 3, 9]
    assert where["t"] == [1, 2, 3, 9]


def test_equation_numbers_read_as_a_list_with_ranges():
    assert me.numbers_text([1]) == "(1)"
    assert me.numbers_text([2, 1]) == "(1), (2)"
    assert me.numbers_text([1, 2, 3, 5, 7, 8, 9, 10]) == "(1)–(3), (5), (7)–(10)"


def test_a_tagged_equation_ends_in_its_number():
    assert me.tagged("u = 0", 4) == r"u = 0 \tag{4}"


def test_the_symbol_table_has_a_row_of_four_cells_for_each_symbol():
    for options in covering():
        rows = me.symbol_table(options).splitlines()
        found = me.symbols(options)
        assert len(rows) == 2 + len(found)
        for row, symbol in zip(rows[2:], found):
            # A pipe in a cell would split it, so the table has none but between cells
            assert row.count("|") == 5, row
            assert row.startswith(f"| ${symbol.tex}$ |")


# ── in words ─────────────────────────────────────────────────────────────────

def test_the_summary_names_every_side():
    for options in setups():
        text = me.summary(options)
        head = "A lid-driven cavity" if options.cavity_walls else "A flow in a rectangle"
        assert text.startswith(head)
        for side in me.SIDES:
            if options.condition(side) != "periodic":
                assert side in text, (options, text)
        if options.east == "periodic":
            assert "periodic along $x$" in text
        if options.south == "periodic":
            assert "$y$" in text


@pytest.mark.parametrize("options, text", [
    (me.Options(), "A lid-driven cavity, with walls at rest on the south, east and west sides "
                   "and the lid sliding along the north side."),
    (me.Options(ramp=True), "A lid-driven cavity, with walls at rest on the south, east and west "
                            "sides and the lid sliding along the north side, sped up from rest."),
    (me.Options(south="periodic", east="periodic"),
     "A flow in a rectangle, with the sides periodic along $x$ and $y$."),
])
def test_the_summary_reads_as_a_sentence(options, text):
    assert me.summary(options) == text


def test_the_assumptions_follow_the_sides():
    base = me.assumptions(me.Options())
    assert "No side fixes the pressure, which is determined only up to a constant." in base
    assert "The lid starts at full speed at once." in base
    assert "The lid starts at full speed at once." not in me.assumptions(me.Options(ramp=True))
    channel = me.assumptions(me.Options(west="inflow", east="outflow"))
    assert not any("up to a constant" in text for text in channel)
    closed = me.assumptions(me.Options(west="inflow"))
    assert "The inflows carry no net flow into the rectangle." in closed
    periodic = me.assumptions(me.Options(south="periodic", east="periodic"))
    assert {"The flow repeats along $y$ with the period $L_y$.",
            "The flow repeats along $x$ with the period $L_x$."} <= set(periodic)
    for options in setups():
        for text in me.assumptions(options):
            inline_math(text)



# ── the LaTeX download ───────────────────────────────────────────────────────

def test_the_latex_is_printable_ascii_but_for_a_dash_an_ellipsis_and_the_e_of_benard():
    for options in covering():
        document = me.latex_document(options)
        assert set(document) - set(map(chr, range(128))) <= set("–…é")
        # No control character but the newlines that end lines: a backslash that Python
        # reads as an escape leaves one, as "$\theta$" would rather than "$\\theta$"
        assert not re.search(r"[\x00-\x09\x0b-\x1f\x7f]", document)


def test_the_latex_numbers_each_equation_as_the_page_does():
    for options in me.EXAMPLES.values():
        document = me.latex_document(options)
        total = sum(len(found.equations) for found in me.sections(options))
        assert document.count(r"\begin{equation}") == total
        assert re.findall(r"\\label\{eq:(\d+)\}", document) == [str(n) for n in range(1, total + 1)]
        for found in me.sections(options):
            for equation in found.equations:
                assert f"\\begin{{equation}}\n{equation}\n" in document


def test_the_latex_holds_the_summary_the_assumptions_and_a_row_for_each_symbol():
    options = me.Options(south="moving", east="periodic", north="free_slip", west="periodic")
    document = me.latex_document(options)
    assert "A flow in a rectangle, with a wall moving along itself on the south side" in document
    assert document.count(r"\item ") == len(me.assumptions(options))
    rows = document.split("\\endhead\n", 1)[1].split(r"\bottomrule", 1)[0].splitlines()
    assert [row.split(" & ")[0] for row in rows] == [f"${s.tex}$" for s in me.symbols(options)]
    assert r"\texttt{NoSlip(\allowbreak{}wall\_velocity)}" in document


def test_text_outside_math_is_escaped():
    assert me._tex_text("a_b & `x_y` $u_{x}$") == r"a\_b \& \texttt{x\_y} $u_{x}$"


def combined_latex():
    """One LaTeX document with every distinct section of every setup's document, and
    a single symbol table with every distinct row, so that one run compiles them all."""
    preamble = table_head = table_tail = ""
    chunks, rows = {}, {}
    for options in covering():
        head, body = me.latex_document(options).split(r"\maketitle", 1)
        preamble = head + r"\maketitle"
        first, *parts = body.rsplit(r"\end{document}", 1)[0].split(r"\section*{")
        chunks.setdefault(first, None)
        for part in (r"\section*{" + part for part in parts):
            if part.startswith(r"\section*{Symbols}"):
                start, rest = part.split("\\endhead\n", 1)
                table, end = rest.split(r"\bottomrule", 1)
                table_head, table_tail = start + "\\endhead\n", r"\bottomrule" + end
                rows.update(dict.fromkeys(table.splitlines()))
            else:
                chunks.setdefault(part, None)
    table = table_head + "\n".join(rows) + "\n" + table_tail
    return "\n".join([preamble, *chunks, table, r"\end{document}", ""])


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not found")
def test_every_part_of_the_latex_documents_compiles_within_the_margins(tmp_path):
    (tmp_path / "all.tex").write_text(combined_latex(), encoding="utf-8")
    result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "all.tex"],
                            cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-3000:]
    log = (tmp_path / "all.log").read_text(encoding="latin-1")
    assert re.findall(r"Overfull \\hbox.*", log) == []



# ── the PDF download ─────────────────────────────────────────────────────────

def test_the_page_can_import_the_equations_without_matplotlib():
    # matplotlib takes a while to load in the browser: only a PDF asked for loads it
    found = subprocess.run([sys.executable, "-c", "import sys, model_equations; "
                            "print('matplotlib' in sys.modules)"],
                           cwd=APP, capture_output=True, text=True, check=True)
    assert found.stdout.strip() == "False"


def test_matplotlib_installs_with_micropip_in_the_browser(monkeypatch):
    # Pyodide's micropip, which stlite installs the app's requirements with: here, a
    # stand-in, as requirements.txt has installed matplotlib already
    asked = []

    async def install(name):
        asked.append(name)
    monkeypatch.setitem(sys.modules, "micropip", types.SimpleNamespace(install=install))

    async def installing():
        await me.install_matplotlib()
    asyncio.run(installing())
    assert asked == ["matplotlib"]
    assert me.matplotlib_installed()


def test_text_falls_into_words_of_text_math_and_code():
    assert me._words("The lid, `ulid`, at $U(t) = 1$, then `simulate` runs.") == [
        [("The", "serif")], [("lid,", "serif")], [("ulid", "monospace"), (",", "serif")],
        [("at", "serif")], [("$U(t) = 1$", "serif"), (",", "serif")], [("then", "serif")],
        [("simulate", "monospace")], [("runs.", "serif")]]


def test_a_pdf_is_the_same_each_time_it_is_made():
    first = me.pdf_document(me.Options())
    assert first.startswith(b"%PDF-") and first.rstrip().endswith(b"%%EOF")
    assert me.pdf_document(me.Options()) == first


def test_each_example_gives_a_pdf_of_its_own():
    documents = {me.pdf_document(options) for options in me.EXAMPLES.values()}
    assert len(documents) == len(me.EXAMPLES)


def combined_pdf_parts():
    """Every distinct summary, assumption, section and symbol row of every setup, to
    set in one PDF."""
    summaries = dict.fromkeys(me.summary(options) for options in covering())
    assumptions = dict.fromkeys(text for options in covering() for text in me.assumptions(options))
    rows = dict.fromkeys(row for options in covering() for row in me._symbol_rows(options))
    numbered, number = [], 1
    for found in distinct_sections():
        numbered.append((found, list(range(number, number + len(found.equations)))))
        number += len(found.equations)
    return " ".join(summaries), list(assumptions), numbered, list(rows)


def test_every_part_of_the_pdfs_sets_within_the_width_of_its_page():
    document, overfull = me._pdf(*combined_pdf_parts())
    assert document.startswith(b"%PDF-")
    assert overfull == []


def test_a_word_or_an_equation_too_wide_for_its_page_is_reported():
    wide = " + ".join(["u"] * 80)
    sections = [(me.Section("Wide", "", (wide,)), [1])]
    _, overfull = me._pdf("", [], sections, [("$x$", "`" + "a" * 80 + "`", "", "")])
    assert overfull == [wide, "a" * 80]


def test_code_too_wide_for_its_width_breaks_after_a_bracket_or_a_dot():
    layout, size = me._Layout(), me._SIZES["table"]
    width = layout._wide([("DifferentiallyHeatedCavity(", "monospace")], size)

    def shown(lines):
        return ["".join(text for word in line for text, _ in word) for line in lines]

    assert shown(layout.lines("`DifferentiallyHeatedCavity(scalars)`", width, size)) == [
        "DifferentiallyHeatedCavity(", "scalars)"]
    assert shown(layout.lines("`IncompressibleCFD.viscosity(pb)`", width, size)) == [
        "IncompressibleCFD.", "viscosity(pb)"]
    # Code that fits stays one word
    assert layout.lines("`IncompressibleCFD.viscosity`", width, size) == [
        [[("IncompressibleCFD.viscosity", "monospace")]]]
    assert layout.overfull == []
    # The heated cavity's Julia names, wider than the symbol table's column for them
    rows = [("$T$", "temperature", "`DifferentiallyHeatedCavity(scalars)`", "(1)")]
    assert me._pdf("", [], [], rows)[1] == []


def test_rk3cn_takes_the_package_s_step_on_the_channel_s_cells_clustered_at_its_walls():
    for model in ("launder_sharma", "chien"):
        options = me.normalise(me.Options(problem="turbulent_channel", viscosity=model))
        stepping = section(options, "Time stepping")
        assert "the package's example of the channel, `dt = 0.05`" in stepping.after
    kepsilon = me.normalise(me.Options(problem="turbulent_channel", viscosity="k_epsilon"))
    assert "`dt = 0.05`" not in section(kepsilon, "Time stepping").after
