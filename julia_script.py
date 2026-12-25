"""The Julia script that runs a setup of the model equations page with IncompressibleCFD.jl.

Like model_equations, nothing here imports Streamlit. script() writes the setup as the
package builds it: a LidDrivenCavity, or a problem of its own that takes the cavity's
values and sets other sides by extending IncompressibleCFD.boundary_conditions; the
scalars, the viscosity and the density models that wrap it; MAC2 on its cells; and
simulate with RK3CN. The values are examples to change: the page sets out the
equations, not their values.
"""

from __future__ import annotations

import math

import model_equations as me

#: The cells along each direction, even, as MAC2 needs.
CELLS = 64
#: A run to a steady state stops when the velocity's residual drops below this.
TOLERANCE = "1e-6"

#: The velocity of a plug inflow through each side, pointing into the rectangle.
_INTO = {"south": "(0.0, 1.0)", "east": "(-1.0, 0.0)", "north": "(0.0, -1.0)",
         "west": "(1.0, 0.0)"}
#: The coordinate along each side, which the data of its condition take as s.
_ALONG = {"south": "x", "north": "x", "east": "y", "west": "y"}

_VISCOSITY_MODELS = {
    "prescribed": "PrescribedViscosity((x, y, t) -> 0.01; bounds = (0.01, 0.01))",
    "power_law": "PowerLaw(consistency = 0.01, index = 0.5, bounds = (1e-3, 0.1))",
    "bingham": "Bingham(viscosity = 1e-3, yield_stress = 1e-2, regularization = 400)",
    "carreau": "Carreau(zero_shear = 0.01, infinite_shear = 1e-3, time = 1.0, index = 0.5)",
}
#: The step the explicit schemes take with a turbulence model, whose viscosity has no bounds
#: known beforehand and so gives them no default step: within the limits of each, as the page
#: sets them out, on the problem's grid of 64 cells over the range of ν + ν_t its flow reaches
#: in a run to its steady state, by the spacing of the narrowest cells: uniform or mapped,
#: clustered toward both sides, or toward one. In the package's turbulent problems, whose ν is
#: small, Euler's and AB2's limits 2ν/U² and ν/U² of the smallest ν + ν_t bind.
#: - In the cavity, on cells uniform, mapped or clustered toward both sides, ν + ν_t reaches
#:   at most 1.28ν, so that 2e-4 is within AB2's h_ν²/(8ν) even on the narrowest of these,
#:   4.9e-3 wide: 2.4e-4. On cells clustered toward one side it reaches 2.1ν, in a corner
#:   where both directions cluster, on cells 2.4e-3 wide: there Euler's h_ν²/(4ν), AB2's
#:   h_ν²/(8ν) and RK3's 2.51 h_ν²/(8ν) are 6.6e-5, 3.3e-5 and 8.3e-5.
#: - In the channel ν + ν_t is smallest at the walls in the first steps: 8.2ν on mapped cells,
#:   3.8ν on cells clustered toward both walls and 2.4ν toward one, where Euler's limit is
#:   4.3e-5, 2.0e-5 and 1.2e-5, and AB2's 2.1e-5, 9.8e-6 and 6.2e-6. RK3's √3 h_c/(2U) is
#:   1.7e-3 on cells clustered toward both walls, and toward one, where x clusters too, its
#:   2.51 h_ν²/(8ν) of the largest ν + ν_t, 118ν, is 4.9e-4. Its 4 cells along x, clustered
#:   or not, leave these steps within the limits: the cells across it decide.
#: - The step's uniform cells see ν + ν_t from 4.5ν to 1600ν, where Euler's limit is 2.6e-4,
#:   AB2's 1.3e-4 and RK3's 0.11.
_TURBULENT_DT = {
    "cavity": {"uniform": {"euler": "2e-4", "ab2": "2e-4", "rk3": "2e-4"},
               "both": {"euler": "2e-4", "ab2": "2e-4", "rk3": "2e-4"},
               "one side": {"euler": "6e-5", "ab2": "3e-5", "rk3": "8e-5"}},
    "turbulent_channel": {"uniform": {"euler": "2e-5", "ab2": "1e-5", "rk3": "1e-3"},
                          "both": {"euler": "1.5e-5", "ab2": "7.5e-6", "rk3": "1e-3"},
                          "one side": {"euler": "1e-5", "ab2": "5e-6", "rk3": "4e-4"}},
    # The block keeps the step's cells uniform
    "turbulent_step": {"uniform": {"euler": "2e-4", "ab2": "1e-4", "rk3": "0.02"}},
}
#: When the flow of each problem with a turbulence model is steady, as RK3 finds it on the
#: problem's grid of 64 cells. Where reaching it takes more steps of dt than simulate's
#: 400 000, a run to it allows half as many again as it needs.
_STEADY_BY = {"cavity": 22, "turbulent_channel": 140, "turbulent_step": 250}
#: With an inflow, the k-ε model takes the values of k and ε the inflow brings, and the
#: flow's conditions on the other sides.
_INFLOW_TURBULENCE = [
    "# An inflow brings k and ε, here of a turbulence intensity of 5% and an eddy viscosity 10",
    "# times the fluid's; the other sides take the flow's conditions",
    "k_in = 1.5 * 0.05^2",
    "ε_in = 0.09 * k_in^2 / (10 * IncompressibleCFD.viscosity(pb))",
    "condition(bc, value) = bc isa Inflow ? Dirichlet(value) : bc isa Periodic ? Periodic() : "
    "Neumann()",
    "sides(value) = map(bc -> condition(bc, value), IncompressibleCFD.boundary_conditions(pb))",
    "pb = WithViscosity(pb, KEpsilon(bcs = (k = sides(k_in), ε = sides(ε_in))))",
]
_DENSITY_MODELS = {
    "prescribed": "PrescribedDensity((x, y, t) -> 1.0; bounds = (1.0, 1.0))",
    # The values of the scalars at a point, by name: here the one scalar, c
    "scalar": "ScalarDensity(values -> 1.0 + values.c; bounds = (1.0, 2.0))",
}


def _side(o: me.Options, side: str) -> str:
    """The velocity's condition on a side of a problem of one's own."""
    condition = o.condition(side)
    along = _ALONG[side]
    if condition == "no_slip":
        return "NoSlip()"
    if condition == "moving" and side == "north":
        return f"NoSlip(({along}, t) -> IncompressibleCFD.lid_speed(pb, t))"
    if condition == "moving":
        return f"NoSlip(({along}, t) -> 1.0)"
    if condition == "free_slip":
        return "FreeSlip()"
    if condition == "periodic":
        return "Periodic()"
    if condition == "outflow":
        return "Outflow()"
    # Without an outflow the inflows must carry no net flow, so these carry none
    has_outflow = any(o.condition(other) == "outflow" for other in me.SIDES)
    return f"Inflow(({along}, t) -> {_INTO[side] if has_outflow else '(0.0, 0.0)'})"


def _scalar_side(condition: str) -> str:
    return {"dirichlet": "Dirichlet(0.0)", "neumann": "Neumann()",
            "periodic": "Periodic()"}[condition]


def _scalar(name: str, diffusivity: str, conditions: list[str], extra: list[str]) -> str:
    """A scalar's Scalar(…), with its conditions on the sides and the keywords given."""
    sides = [f"{side} = {_scalar_side(condition)}" for side, condition in zip(me.SIDES, conditions)]
    keywords = [f"diffusivity = {diffusivity}",
                "bcs = (" + ", ".join(sides[:2]) + ",\n                  "
                + ", ".join(sides[2:]) + ")", *extra]
    return f"{name} = Scalar(" + ",\n           ".join(keywords) + ")"


#: A scalar's buoyancy, as the page's script takes it.
_BUOYANCY = "buoyancy = Buoyancy(expansion = 1.0, gravity = (0.0, -1.0), reference = 0.0)"


def _spacing(o: me.Options, direction: str) -> str:
    spacing = getattr(o, f"{direction}_spacing")
    if spacing == "both":
        return "ClusteredSpacing(1.5)"
    if spacing == "mapped":
        # Cells 0.85 times as wide as uniform ones at the ends, 1.15 times in the middle
        return "MappedSpacing(ξ -> ξ - 0.15 * sin(2π * ξ) / 2π)"
    return f"ClusteredSpacing(2.0; toward = :{spacing})"


def _turbulent_dt(o: me.Options) -> str:
    """The step of an explicit scheme with a turbulence model."""
    # The channel's narrowest cells are those across it, at its walls
    spacings = {o.y_spacing} if o.problem == "turbulent_channel" else {o.x_spacing, o.y_spacing}
    # A spacing clustered toward one side has that side's name
    narrowest = ("one side" if spacings & set(me.SIDES) else
                 "both" if "both" in spacings else "uniform")
    return _TURBULENT_DT[o.problem][narrowest][o.time_scheme]


def _cavity(o: me.Options) -> str:
    tramp = "1.0" if o.ramp else "0.0"
    return f"LidDrivenCavity(Re = 100.0, ulid = 1.0, tramp = {tramp}, Lx = 1.0, Ly = 1.0)"


def _package_problem(o: me.Options) -> list[str]:
    """The lines that build one of the package's problems, at its type's defaults."""
    if o.problem == "step":
        return ["# The step: Re, the length L of the channel behind it, and that of the inlet "
                "channel ahead",
                "# of it, or 0.0 for none",
                f"pb = BackwardFacingStep(Re = 800.0, L = 30.0, inlet = {_INLET if o.inlet else 0.0})"]
    if o.problem == "turbulent_channel":
        return ["# The channel: Re_τ and its length L, between walls at y = 0 and y = 2, and the "
                "k-ε model",
                "# of turbulence, with wall functions",
                "pb = TurbulentChannel(Re_τ = 1000.0, L = 1.0, model = KEpsilon())"]
    if o.problem == "turbulent_step":
        return ["# The step: Re, the lengths of the channel ahead of it and behind it, the "
                "inflow's",
                "# turbulence intensity Tu and the ratio of its eddy viscosity to the fluid's, "
                "and the k-ε",
                "# model of turbulence, with wall functions",
                "pb = TurbulentBackwardStep(Re = 34300.0, upstream = 100.0, downstream = 50.0, "
                "Tu = 0.01,",
                "                           ratio = 10.0, model = KEpsilon())"]
    if o.problem == "heated_cavity":
        return ["# The cavity: Ra, Pr and its height H, in units of its width",
                "pb = DifferentiallyHeatedCavity(Ra = 1e5, Pr = 0.71, H = 1.0)"]
    return ["# The layer: Ra, Pr, its length L, in units of its height, whether it is periodic "
            "along x,",
            "# and the amplitude of the perturbation the temperature starts with",
            f"pb = RayleighBenard(Ra = 1e4, Pr = 0.71, L = 1.0, "
            f"periodic = {'true' if o.periodic else 'false'}, perturbation = 0.01)"]


#: The length of the step's inlet channel, as the package's README has it.
_INLET = 10.0


def _cells(o: me.Options, cells: int) -> tuple[int, int]:
    """The cells along x and y: cells along each; along the step's channel a quarter as many
    across it, at least 4, and as many along each unit of its length; along the turbulent
    channel 4, where the flow does not change, and half as many across it; and along each
    unit of length of the turbulent step, the step's height, an eighth as many, rounded down
    to an even number and at least 2, across and along, so that the block's edges lie on
    grid lines."""
    if o.problem == "turbulent_channel":
        return 4, 2 * max(cells // 4, 1)
    if o.problem == "turbulent_step":
        per_unit = 2 * max(cells // 16, 1)
        return 150 * per_unit, 9 * per_unit
    if o.problem != "step":
        return cells, cells
    across = max(cells // 4, 4)
    return across * round(30.0 + (_INLET if o.inlet else 0.0)), across


def _problem(o: me.Options) -> list[str]:
    """The lines that build the problem pb, wrapped by its scalar and models."""
    if o.problem != "cavity":
        return _package_problem(o)
    if o.cavity_walls:
        lines = ["# The cavity: Re, the lid speed ulid, its ramp time tramp and the size Lx × Ly",
                 f"pb = {_cavity(o)}"]
    else:
        lines = [
            "# A problem of its own: the cavity's Re, ulid, tramp, Lx and Ly, with other sides",
            "struct Setup <: Problem",
            "    cavity::LidDrivenCavity",
            "end",
            "for f in (:domain, :viscosity, :velocity_scale, :ramp_time)",
            "    @eval IncompressibleCFD.$f(pb::Setup) = IncompressibleCFD.$f(pb.cavity)",
            "end",
            "IncompressibleCFD.lid_speed(pb::Setup, t) = IncompressibleCFD.lid_speed(pb.cavity, t)",
            "IncompressibleCFD.boundary_conditions(pb::Setup) = (",
            *[f"    {side} = {_side(o, side)}," for side in me.SIDES],
            ")",
            f"pb = Setup({_cavity(o)})",
        ]
    if o.scalar:
        extra = (["source = (x, y, t) -> 0.0"] if o.source else []) + (
            ["initial = (x, y) -> 0.0"] if o.initial else []) + (
            [_BUOYANCY] if o.buoyancy else [])
        lines += ["", "# The scalar c, which the flow carries",
                  _scalar("c", "0.01", [o.scalar_condition(side) for side in me.SIDES], extra)]
        if o.second_scalar:
            lines += ["", "# A second scalar T, which the flow carries too, with conditions and "
                      "a diffusivity of its own",
                      _scalar("T", "0.02", [o.second_scalar_condition(side) for side in me.SIDES],
                              [_BUOYANCY] if o.second_scalar_buoyancy else [])]
        lines.append("pb = WithScalars(pb, (; c, T))" if o.second_scalar
                     else "pb = WithScalars(pb, (; c))")
    if o.turbulent:
        lines += ["", "# The k-ε model of turbulence, with wall functions: its eddy viscosity joins "
                  "the fluid's,", "# which Re still sets"]
        lines += (_INFLOW_TURBULENCE if any(o.condition(side) == "inflow" for side in me.SIDES)
                  else ["pb = WithViscosity(pb, KEpsilon())"])
    elif o.viscosity != "constant":
        lines += ["", "# The viscosity, which Re no longer sets",
                  f"pb = WithViscosity(pb, {_VISCOSITY_MODELS[o.viscosity]})"]
    if o.density != "constant":
        lines += ["", "# The density, relative to the reference density",
                  f"pb = WithDensity(pb, {_DENSITY_MODELS[o.density]})"]
    return lines


def _discretization(o: me.Options, cells: int) -> str:
    """MAC2 on cells × cells cells, or the step's, stretched as the setup has them; MAC4 on
    cells × cells; or the DGSEM on elements of degree 4, an eighth as many along y and as
    many more along x as MAC2 has cells."""
    if o.discretization == "mac4":
        return f"MAC4({cells})"
    nx, ny = _cells(o, cells)
    if o.discretization == "dgsem":
        elements = max(ny // 8, 1)
        return f"DGSEM({max(elements * nx // ny, 1)}, {elements}, 4)"
    spacings = [f"{d} = {_spacing(o, d)}" for d in ("x", "y")
                if getattr(o, f"{d}_spacing") != "uniform"]
    if o.convection != "central":
        spacings.insert(0, f"scheme = {_CONVECTIONS[o.convection]}")
    mac = f"MAC2({nx}, {ny}"
    return mac + ("; " + ",\n            ".join(spacings) if spacings else "") + ")"


#: Blend's weight is an example, between central (0) and upwind (1).
_CONVECTIONS = {"blend": "Blend(0.5)", "van_leer": "VanLeer()", "koren": "Koren()",
                "minmod": "Minmod()", "superbee": "Superbee()", "mc": "MC()"}


_SCHEMES = {"euler": "Euler()", "ab2": "AB2()", "rk3": "RK3()", "rk3cn": "RK3CN()"}

#: The verification page's studies of the order in space (data/mms_space.csv), as its script
#: julia/results/slow/mms_space.jl runs them: each discretization on n cells or elements
#: across, and each manufactured solution.
STUDY_DISCRETIZATIONS = {"MAC2 central": "n -> MAC2(n; scheme = Central())",
                         "MAC2 van Leer": "n -> MAC2(n; scheme = VanLeer())",
                         "MAC4": "n -> MAC4(n)",
                         **{f"DGSEM p={p}": f"K -> DGSEM(K, {p})" for p in (2, 3, 4)}}
STUDY_SOLUTIONS = {"default": "ManufacturedSolution()",
                   "generic": "ManufacturedSolution(Re = 10.0, generic = true)"}


def study_grids(solution: str) -> tuple[int, ...]:
    """The cells or elements across of the grids a study runs on here: coarser than the
    verification page's, so that it takes seconds."""
    return (2, 4, 8) if solution.startswith("DGSEM") else (8, 16, 32)


def study_script(solution: str, flow: str, scheme: str = "rk3cn") -> str:
    """The Julia script of a convergence study: the verification page's discretization
    `solution` against its manufactured solution `flow`, on the grids of study_grids, with
    the time scheme `scheme`, to the steady state."""
    grids = ", ".join(map(str, study_grids(solution)))
    return "\n".join([
        f"# The order in space of {solution} against the {flow} manufactured solution, as the",
        "# verification page of the IncompressibleCFD app finds it, on coarser grids",
        "using IncompressibleCFD",
        f"pb = {STUDY_SOLUTIONS[flow]}",
        f"study = mms_convergence({STUDY_DISCRETIZATIONS[solution]}, ({grids}); pb,",
        f"                        ts = {_SCHEMES[scheme]})",
        'println("n: ", study.ns, ", velocity errors: ", study.eu, ", pressure errors: ", study.ep)',
    ]) + "\n"


#: The quantities of each of the gallery's benchmarks, as its tables name them, from what
#: the package's example's analyse gives back.
BENCHMARK_QUANTITIES = {
    "heated_cavity": "(psi_mid = r.ψmid, psi_max = r.ψmax, psi_max_x = r.xψ, psi_max_y = r.yψ,\n"
                     "             u_max = r.umax, u_max_y = r.yu, v_max = r.vmax, v_max_x = r.xv,\n"
                     "             Nu = r.nu, Nu_max = r.numax, Nu_max_y = r.ynu)",
    "step": "(x1 = r.x1, x2 = r.x2, x3 = r.x3, psi_lower = r.lower.ψ, x_lower = r.lower.x,\n"
            "             y_lower = r.lower.y, omega_lower = r.lower.ω, psi_upper = r.upper.ψ,\n"
            "             x_upper = r.upper.x, y_upper = r.upper.y, omega_upper = r.upper.ω)",
}


def benchmark_script(benchmark: str, cells: int, ra: float | None = None) -> str:
    """The Julia script of one of the gallery's benchmarks, on a grid of `cells` cells
    across: the heated cavity at the Rayleigh number ra, or the backward-facing step at
    Re = 800, which takes none, on 30 times as many cells along it. It runs the package's example as the
    gallery's script in julia/results/slow/ does, whose helpers analyse it, and sets
    benchmark to its quantities."""
    if benchmark == "heated_cavity":
        rayleigh = f"1e{round(math.log10(ra))}"
        lines = [
            f"# The differentially heated cavity at Ra = {rayleigh} on {cells} × {cells} cells, as "
            "the gallery of",
            "# the IncompressibleCFD app runs it on finer grids (julia/results/slow/heated_cavity.jl):",
            "# the package's example, MAC2 with central convection and RK3CN from rest to a residual",
            "# of 1e-7, analysed by the example's helpers",
            "using IncompressibleCFD",
            'include(joinpath(pkgdir(IncompressibleCFD), "examples", "differentially_heated_cavity",',
            '                 "helpers.jl"))',
            f"s = solve({rayleigh}, {cells})",
            f"r = analyse(s, {rayleigh})",
        ]
    else:
        lines = [
            f"# Gartling's (1990) backward-facing step at Re = 800 on {30 * cells} × {cells} cells, "
            "as the gallery",
            "# of the IncompressibleCFD app runs it on finer grids (julia/results/slow/step_re800.jl):",
            "# the package's example, MAC2 with central convection and RK3CN from rest to a residual",
            "# of 1e-6, analysed by the example's helpers",
            "using IncompressibleCFD",
            'include(joinpath(pkgdir(IncompressibleCFD), "examples", "backward_facing_step", '
            '"helpers.jl"))',
            f"s = simulate(BackwardFacingStep(L = 30.0), MAC2({30 * cells}, {cells}), RK3CN(); "
            "tol = 1e-6)",
            "r = analyse(s)",
        ]
    return "\n".join(lines + [
        f"benchmark = {BENCHMARK_QUANTITIES[benchmark]}",
        'foreach(((name, value),) -> println(name, " = ", value), pairs(benchmark))',
    ]) + "\n"


def _maxit(o: me.Options, dt: str) -> int | None:
    """The most steps of a run to the steady state with the step dt, where simulate's
    400 000 fall short: half as many again as it needs, rounded up to two figures."""
    steps = 1.5 * _STEADY_BY[o.problem] / float(dt)
    if steps <= 400_000:
        return None
    unit = 10 ** (math.floor(math.log10(steps)) - 1)
    return math.ceil(steps / unit) * unit


def script(options: me.Options, cells: int = CELLS, tend: float | None = None) -> str:
    """The Julia script of a setup: build it on cells × cells cells, run it to a steady
    state, or up to the time tend, and report the run."""
    o = me.normalise(options)
    scheme = _SCHEMES[o.time_scheme]
    # A turbulence model gives the explicit schemes no default step
    explicit = o.turbulent and o.time_scheme != "rk3cn"
    step = _turbulent_dt(o) if explicit else ""
    dt = f"dt = {step}, " if explicit else ""
    maxit = _maxit(o, step) if explicit and tend is None else None
    lines = [
        "# " + line for line in _wrap(me.summary(o).replace("$", ""), 90)
    ] + [
        "# The values are examples to change. The model equations page of the",
        "# IncompressibleCFD app sets out the equations this script solves.",
        "using IncompressibleCFD",
        "",
        *_problem(o),
        "",
        *["# " + line for line in _wrap(
            "This setup is beyond the discretization: " + " ".join(me.unsupported(o)), 90)
          if me.unsupported(o)],
        f"disc = {_discretization(o, cells)}",
        *(["# A turbulence model's viscosity has no bounds known beforehand, so the explicit "
           "schemes", "# need dt: one within their limits over the range of ν + ν_t"]
          if explicit else []),
        *([f"# The flow is steady by t ≈ {_STEADY_BY[o.problem]}, and maxit allows half as many "
           "steps of dt again as that takes"] if maxit else []),
        *(["# To a steady state, or up to a time with tend = … in place of tol",
           f"s = simulate(pb, disc, {scheme}; {dt}{f'maxit = {maxit:_}, ' if maxit else ''}"
           f"tol = {TOLERANCE})"] if tend is None else
          [f"s = simulate(pb, disc, {scheme}; {dt}tend = {tend})"]),
        'println("steps: ", s.iters, ", time: ", s.t, ", max |div u|: ", s.divmax)',
    ]
    return "\n".join(lines) + "\n"


def _wrap(text: str, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}" if line else word
    return lines + [line] if line else lines
