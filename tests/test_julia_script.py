"""The Julia script of each setup, checked without Julia, and parsed by Julia where it is
installed."""

import re
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import julia_script as js
import model_equations as me
from test_model_equations import covering

sys.path.insert(0, str(APP / "julia"))
import write_scripts  # noqa: E402


def balanced(code):
    """Whether the brackets of code pair up, outside strings."""
    pairs, stack = {")": "(", "]": "[", "}": "{"}, []
    for char in re.sub(r'"[^"]*"', '""', code):
        if char in "([{":
            stack.append(char)
        elif char in pairs and (not stack or stack.pop() != pairs[char]):
            return False
    return not stack


def side_of_setup(code, side):
    """The velocity's condition on a side, as the problem of its own sets it."""
    return re.search(rf"^    {side} = (.*),$", code, flags=re.M).group(1)


def test_every_setup_has_a_script_that_builds_it_and_runs_it():
    # The covering setups have every flow, and every kind of scalar, model and spacing
    for options in covering():
        code = js.script(options)
        assert code.startswith("# ") and code.endswith("\n")
        assert "using IncompressibleCFD\n" in code
        # A turbulence model gives the explicit schemes no default step
        explicit = options.turbulent and options.time_scheme != "rk3cn"
        # and RK3CN on the cells that resolve the channel's viscous sublayer, or in the tall
        # cavity, the package's example's
        step = js._turbulent_dt(options) if options.turbulent else ""
        assert bool(step) == (explicit or js._resolves_sublayer(options)
                              or options.turbulent_convection)
        dt = f"dt = {step}, " if step else ""
        # A model's turbulence decaying away, or a phase field's flow that does not settle,
        # up to a time; otherwise the steps a run to the steady state needs where simulate's
        # 400 000 fall short
        maxit = js._maxit(options, step) if step else None
        steps = f"maxit = {maxit:_}, " if maxit else ""
        end = (f"tend = {js._DECAYED_TEND}" if options.decaying else
               f"tend = {js._PHASE_TEND[options.problem]}" if options.problem in js._PHASE_TEND
               else f"{steps}tol = 1e-6")
        scheme = js._SCHEMES[options.time_scheme]
        assert f"s = simulate(pb, disc, {scheme}; {dt}{end})" in code
        assert ("struct Setup <: Problem" in code) == (options.problem == "cavity"
                                                       and not options.cavity_walls)
        scalars = "(; c, T)" if options.second_scalar else "(; c)"
        assert (f"WithScalars(pb, {scalars})" in code) == options.scalar


def test_each_script_is_well_formed():
    for options in covering():
        code = js.script(options)
        assert balanced(code), options
        assert all(len(line) <= 100 for line in code.splitlines()), options
        # The summary's TeX loses its dollars in the comments
        assert not any("$" in line for line in code.splitlines() if line.startswith("#"))


def test_the_script_opens_with_the_summary():
    options = me.Options(east="outflow", west="inflow", north="no_slip")
    head = js.script(options).split("# The values", 1)[0]
    assert " ".join(line.removeprefix("# ") for line in head.splitlines()) == me.summary(options)


def test_the_cavity_is_a_lid_driven_cavity():
    code = js.script(me.Options())
    assert "pb = LidDrivenCavity(Re = 100.0, ulid = 1.0, tramp = 0.0, Lx = 1.0, Ly = 1.0)" in code
    assert "tramp = 1.0" in js.script(me.Options(ramp=True))
    assert "disc = MAC2(64, 64)\n" in code


@pytest.mark.parametrize("side, condition, expected", [
    ("south", "no_slip", "NoSlip()"),
    ("north", "moving", "NoSlip((x, t) -> IncompressibleCFD.lid_speed(pb, t))"),
    ("south", "moving", "NoSlip((x, t) -> 1.0)"),
    ("east", "moving", "NoSlip((y, t) -> 1.0)"),
    ("north", "free_slip", "FreeSlip()"),
    ("east", "outflow", "Outflow()"),
])
def test_each_side_of_a_problem_of_its_own_takes_its_condition(side, condition, expected):
    options = me.Options(**{side: condition, "west": "free_slip"})
    assert side_of_setup(js.script(options), side) == expected


def test_periodic_sides_are_periodic_in_pairs():
    code = js.script(me.normalise(me.Options(south="periodic", east="periodic")))
    assert [side_of_setup(code, side) for side in me.SIDES] == ["Periodic()"] * 4


def test_inflows_point_into_the_rectangle_and_carry_nothing_without_an_outflow():
    through = js.script(me.Options(east="outflow", west="inflow", north="inflow"))
    assert side_of_setup(through, "west") == "Inflow((y, t) -> (1.0, 0.0))"
    assert side_of_setup(through, "north") == "Inflow((x, t) -> (0.0, -1.0))"
    closed = js.script(me.Options(west="inflow"))
    assert side_of_setup(closed, "west") == "Inflow((y, t) -> (0.0, 0.0))"


def test_a_problem_of_its_own_takes_the_values_of_the_cavity():
    code = js.script(me.Options(north="free_slip"))
    assert "pb = Setup(LidDrivenCavity(Re = 100.0" in code
    for method in (":domain", ":viscosity", ":velocity_scale", ":ramp_time"):
        assert method in code
    assert "IncompressibleCFD.lid_speed(pb::Setup, t)" in code


def test_the_scalar_takes_its_conditions_and_its_options():
    options = me.Options(scalar=True, scalar_east="neumann", source=True, initial=True,
                         buoyancy=True)
    code = js.script(options)
    assert ("bcs = (south = Dirichlet(0.0), east = Neumann(),\n"
            "                  north = Dirichlet(0.0), west = Dirichlet(0.0))") in code
    assert "source = (x, y, t) -> 0.0" in code
    assert "initial = (x, y) -> 0.0" in code
    assert "buoyancy = Buoyancy(expansion = 1.0, gravity = (0.0, -1.0), reference = 0.0)" in code
    plain = js.script(me.Options(scalar=True))
    assert not any(word in plain for word in ("source =", "initial =", "buoyancy ="))
    periodic = js.script(me.normalise(me.Options(east="periodic", scalar=True)))
    assert "east = Periodic(),\n                  north = Dirichlet(0.0), west = Periodic()" \
        in periodic


@pytest.mark.parametrize("variant, problem, disc", [
    ({"problem": "step"}, "BackwardFacingStep(Re = 800.0, L = 30.0, inlet = 0.0)",
     "MAC2(480, 16)"),
    ({"problem": "step", "inlet": True}, "BackwardFacingStep(Re = 800.0, L = 30.0, inlet = 10.0)",
     "MAC2(640, 16)"),
    ({"problem": "step", "discretization": "dgsem"},
     "BackwardFacingStep(Re = 800.0, L = 30.0, inlet = 0.0)", "DGSEM(60, 2, 4)"),
    ({"problem": "heated_cavity"}, "DifferentiallyHeatedCavity(Ra = 1e5, Pr = 0.71, H = 1.0)",
     "MAC2(64, 64)"),
    ({"problem": "rayleigh_benard", "periodic": True},
     "RayleighBenard(Ra = 1e4, Pr = 0.71, L = 1.0, periodic = true, perturbation = 0.01)",
     "MAC2(64, 64)"),
    ({"problem": "turbulent_channel"},
     "TurbulentChannel(Re_τ = 1000.0, L = 1.0, model = KEpsilon())", "MAC2(4, 32)"),
    ({"problem": "turbulent_channel", "viscosity": "chien"},
     "TurbulentChannel(Re_τ = 1000.0, L = 1.0, model = ChienKEpsilon())",
     "MAC2(4, 64; y = ClusteredSpacing(2.5))"),
    ({"problem": "turbulent_step"},
     "TurbulentBackwardStep(Re = 34300.0, upstream = 100.0, downstream = 50.0, Tu = 0.01,\n"
     "                           ratio = 10.0, model = KEpsilon())", "MAC2(1200, 72)"),
])
def test_each_problem_s_script_builds_its_type_at_its_defaults(variant, problem, disc):
    options = me.normalise(me.Options(**variant))
    code = js.script(options)
    assert f"\npb = {problem}\n" in code
    assert f"\ndisc = {disc}\n" in code
    assert "struct Setup" not in code and "WithScalars" not in code
    # A block takes RK3, as the package's README runs it, and with a turbulence model a step
    # of its own, as does the channel's with a model that resolves its sublayer
    scheme = "RK3()" if options.blocks else "RK3CN()"
    dt = ("dt = 0.02, " if options.problem == "turbulent_step"
          else "dt = 0.05, " if js._resolves_sublayer(options) else "")
    assert f"s = simulate(pb, disc, {scheme}; {dt}tol = 1e-6)" in code


def test_the_step_takes_a_quarter_as_many_cells_across_its_channel_and_at_least_4():
    step = me.Options(problem="step")
    assert "disc = MAC2(120, 4)" in js.script(step, cells=16, tend=0.05)
    assert "disc = MAC2(120, 4)" in js.script(step, cells=8)
    assert "disc = DGSEM(30, 1, 4)" in js.script(replace(step, discretization="dgsem"), cells=16)


def test_the_turbulent_problems_take_cells_of_their_own():
    channel = me.Options(problem="turbulent_channel")
    # 4 along the channel, where the flow does not change, and half as many across it
    assert "disc = MAC2(4, 8)" in js.script(channel, cells=16, tend=0.05)
    assert "disc = MAC2(4, 4)" in js.script(channel, cells=8)
    assert "disc = DGSEM(1, 1, 4)" in js.script(replace(channel, discretization="dgsem"),
                                                cells=16)
    # As many across it, clustered at the walls as the package's example has them, with a
    # model that resolves the viscous sublayer: on 64, the first centres lie at y⁺ = 1.1
    for model in me.RESOLVING_MODELS:
        resolving = replace(channel, viscosity=model)
        code = js.script(resolving)
        assert "\ndisc = MAC2(4, 64; y = ClusteredSpacing(2.5))\n" in code
        assert "# centres of those next to the walls lie at y⁺ = 1.1, which the model" in code
        code = js.script(resolving, cells=16, tend=0.05)
        assert "\ndisc = MAC2(4, 16; y = ClusteredSpacing(2.5))\n" in code
        assert "lie at y⁺ = 5.8," in code
        # The clustering along x stays the page's
        assert ("disc = MAC2(4, 64; x = ClusteredSpacing(1.5),\n"
                "            y = ClusteredSpacing(2.5))") in js.script(
            replace(resolving, x_spacing="both"))
    # An eighth as many, an even number and at least 2, along each unit of length of the
    # step, whose block's edges then lie on grid lines
    step = me.Options(problem="turbulent_step")
    assert "disc = MAC2(300, 18)" in js.script(step, cells=16, tend=0.05)
    assert "disc = MAC2(300, 18)" in js.script(step, cells=8)
    assert "disc = MAC2(600, 36)" in js.script(step, cells=32)


def test_a_second_scalar_takes_conditions_a_diffusivity_and_a_buoyancy_of_its_own():
    options = me.Options(scalar=True, source=True, second_scalar=True,
                         second_scalar_south="neumann", second_scalar_buoyancy=True)
    code = js.script(options)
    c, T = code.index("c = Scalar("), code.index("T = Scalar(")
    assert c < T < code.index("pb = WithScalars(pb, (; c, T))")
    assert code[T:].startswith(
        "T = Scalar(diffusivity = 0.02,\n"
        "           bcs = (south = Neumann(), east = Dirichlet(0.0),\n"
        "                  north = Dirichlet(0.0), west = Dirichlet(0.0)),\n"
        "           buoyancy = Buoyancy(expansion = 1.0, gravity = (0.0, -1.0), "
        "reference = 0.0))\n")
    # The first keeps its own source and stays without buoyancy
    assert "source = (x, y, t) -> 0.0" in code[c:T] and "buoyancy" not in code[c:T]
    plain = js.script(me.Options(scalar=True, second_scalar=True))
    assert "west = Dirichlet(0.0)))\npb = WithScalars(pb, (; c, T))" in plain


@pytest.mark.parametrize("model, constructor", [
    ("prescribed", "PrescribedViscosity("), ("power_law", "PowerLaw("),
    ("bingham", "Bingham("), ("carreau", "Carreau("),
])
def test_each_viscosity_model_wraps_the_problem(model, constructor):
    assert f"pb = WithViscosity(pb, {constructor}" in js.script(me.Options(viscosity=model))


def test_the_k_epsilon_model_wraps_the_problem():
    assert "\npb = WithViscosity(pb, KEpsilon())\n" in js.script(me.Options(viscosity="k_epsilon"))
    code = js.script(me.Options(viscosity="k_epsilon", east="outflow"))
    assert "pb = WithViscosity(pb, KEpsilon())" in code
    assert code.index("pb = Setup(") < code.index("pb = WithViscosity(")


@pytest.mark.parametrize("model, kind, bcs", [
    ("launder_sharma", "LaunderSharmaKEpsilon",
     "(k = sides(k_in, Dirichlet(0.0)), ε = sides(ε_in, Dirichlet(0.0)))"),
    ("chien", "ChienKEpsilon",
     "(k = sides(k_in, Dirichlet(0.0)), ε = sides(ε_in, Dirichlet(0.0)))"),
    # The wall treatment sets ω next to a wall
    ("k_omega", "KOmega", "(k = sides(k_in, Dirichlet(0.0)), ω = sides(ω_in, Neumann()))"),
    ("spalart_allmaras", "SpalartAllmaras",
     "(ν̃ = sides(3 * IncompressibleCFD.viscosity(pb), Dirichlet(0.0)),)"),
])
def test_a_model_that_resolves_the_sublayer_keeps_its_walls_by_an_inflow(model, kind, bcs):
    assert f"\npb = WithViscosity(pb, {kind}())\n" in js.script(me.Options(viscosity=model))
    code = js.script(me.Options(viscosity=model, east="outflow", north="no_slip",
                                west="inflow"))
    # The bcs replace all the model's own, so the walls take theirs from them too
    assert ("condition(bc, value, wall) = bc isa Inflow ? Dirichlet(value) : bc isa NoSlip ? "
            "wall :\n"
            "                             bc isa Periodic ? Periodic() : Neumann()\n") in code
    assert f"\nbcs = {bcs}\npb = WithViscosity(pb, {kind}(; bcs))\n" in code


@pytest.mark.parametrize("problem, steps, maxits", [
    ("cavity", {"euler": "2e-4", "ab2": "2e-4", "rk3": "2e-4"}, {}),
    ("turbulent_channel", {"euler": "2e-5", "ab2": "1e-5", "rk3": "1e-3"},
     {"euler": "11_000_000", "ab2": "21_000_000"}),
    ("turbulent_step", {"euler": "2e-4", "ab2": "1e-4", "rk3": "0.02"},
     {"euler": "1_900_000", "ab2": "3_800_000"}),
])
def test_the_explicit_schemes_take_dt_with_a_turbulence_model(problem, steps, maxits):
    for scheme, constructor in js._SCHEMES.items():
        options = me.normalise(me.Options(problem=problem, viscosity="k_epsilon",
                                          time_scheme=scheme))
        if options.time_scheme != scheme:
            continue        # the turbulent step's block takes no RK3CN
        dt = f"dt = {steps[scheme]}, " if scheme in steps else ""
        # A run to the steady state allows the steps it needs, half as many again, where
        # simulate's 400 000 fall short: the channel is steady by t ≈ 140, the step by 250
        maxit = f"maxit = {maxits[scheme]}, " if scheme in maxits else ""
        code = js.script(options)
        assert f"s = simulate(pb, disc, {constructor}; {dt}{maxit}tol = 1e-6)" in code
        assert ("maxit allows half as many steps of dt again as that takes\n" in code) == (
            bool(maxit))
        assert f"s = simulate(pb, disc, {constructor}; {dt}tend = 0.05)" in js.script(
            options, cells=16, tend=0.05)


@pytest.mark.parametrize("problem, x, y, steps", [
    ("cavity", "both", "mapped", {"euler": "2e-4", "ab2": "2e-4", "rk3": "2e-4"}),
    # Within the limits of the narrowest cells, at the cavity's corner, which take more steps
    # to the steady state than simulate's 400 000
    *(("cavity", x, y, {"euler": "6e-5, maxit = 550_000", "ab2": "3e-5, maxit = 1_100_000",
                        "rk3": "8e-5, maxit = 420_000"}) for x, y in (
        ("east", "uniform"), ("uniform", "south"), ("west", "north"), ("both", "north"))),
    # The channel's cells across it decide, at its walls
    *(("turbulent_channel", x, "mapped", {"euler": "2e-5, maxit = 11_000_000",
                                          "ab2": "1e-5, maxit = 21_000_000", "rk3": "1e-3"})
      for x in ("both", "east")),
    *(("turbulent_channel", x, "both", {"euler": "1.5e-5, maxit = 14_000_000",
                                        "ab2": "7.5e-6, maxit = 28_000_000", "rk3": "1e-3"})
      for x in ("uniform", "west")),
    *(("turbulent_channel", x, y, {"euler": "1e-5, maxit = 21_000_000",
                                   "ab2": "5e-6, maxit = 42_000_000",
                                   "rk3": "4e-4, maxit = 530_000"})
      for x, y in (("uniform", "south"), ("east", "north"))),
])
def test_the_explicit_schemes_take_smaller_steps_on_clustered_cells(problem, x, y, steps):
    for scheme, step in steps.items():
        options = me.Options(problem=problem, viscosity="k_epsilon", time_scheme=scheme,
                             x_spacing=x, y_spacing=y)
        assert me.normalise(options) == options
        assert f"; dt = {step}, tol = 1e-6)" in js.script(options)


@pytest.mark.parametrize("x, y, steps", [
    # Steady by t ≈ 40: on uniform or mapped cells within simulate's 400 000 steps
    *((x, y, {scheme: "2e-4" for scheme in ("euler", "ab2", "rk3")})
      for x, y in (("uniform", "uniform"), ("mapped", "uniform"))),
    ("both", "uniform", {"euler": "5e-5, maxit = 1_200_000", "ab2": "2.5e-5, maxit = 2_400_000",
                         "rk3": "6e-5, maxit = 1_000_000"}),
    *((x, y, {"euler": "1.2e-5, maxit = 5_000_000", "ab2": "6e-6, maxit = 10_000_000",
              "rk3": "1.5e-5, maxit = 4_000_000"})
      for x, y in (("west", "uniform"), ("both", "north"))),
])
def test_the_cavity_with_an_inflow_takes_steps_of_its_own(x, y, steps):
    # Its models that resolve the viscous sublayer take a larger eddy viscosity than the
    # closed cavity's; an inflow leaves SST out
    for model in set(me.RESOLVING_MODELS) - {"sst"}:
        for scheme, step in steps.items():
            options = me.Options(viscosity=model, time_scheme=scheme, x_spacing=x,
                                 y_spacing=y, west="inflow")
            assert me.normalise(options) == options
            code = js.script(options)
            assert f"; dt = {step}, tol = 1e-6)" in code
            assert ("The flow is steady by t ≈ 40" in code) == ("maxit" in step)


@pytest.mark.parametrize("model, fields", [
    ("launder_sharma", "k and ε decay"), ("chien", "k and ε decay"),
    ("k_omega", "k and ω decay"), ("sst", "k and ω decay"), ("spalart_allmaras", "ν̃ decays"),
])
def test_a_run_goes_up_to_a_time_where_the_turbulence_decays(model, fields):
    # In the cavity's laminar flow the turbulence of a model that resolves the viscous
    # sublayer decays away, and simulate's residual does not drop until it underflows
    code = js.script(me.Options(viscosity=model))
    assert "\ns = simulate(pb, disc, RK3CN(); tend = 30.0)\n" in code
    assert f"# {fields} away in this laminar flow" in code
    assert "the run goes up to t = 30, past the" in code.replace("\n# ", " ")
    assert "s = simulate(pb, disc, RK3CN(); tend = 0.05)" in js.script(me.Options(viscosity=model),
                                                                     cells=16, tend=0.05)
    # An inflow brings them in, and the k-ε model's wall functions keep them up
    for options in (me.Options(viscosity=model, west="inflow", east="outflow"),
                    me.Options(viscosity="k_epsilon")):
        assert "\ns = simulate(pb, disc, RK3CN(); tol = 1e-6)\n" in js.script(options)


@pytest.mark.parametrize("model, constructor", [
    ("prescribed", "PrescribedDensity("), ("scalar", "ScalarDensity(values -> 1.0 + values.c"),
])
def test_each_density_model_wraps_the_problem_after_the_scalar(model, constructor):
    code = js.script(me.Options(scalar=True, density=model, viscosity="bingham"))
    density = code.index(f"pb = WithDensity(pb, {constructor}")
    assert code.index("pb = WithScalars(") < code.index("pb = WithViscosity(") < density


@pytest.mark.parametrize("x, y, expected", [
    ("both", "uniform", "MAC2(64, 64; x = ClusteredSpacing(1.5))"),
    ("west", "north", "MAC2(64, 64; x = ClusteredSpacing(2.0; toward = :west),\n"
                      "            y = ClusteredSpacing(2.0; toward = :north))"),
    ("uniform", "mapped", "MAC2(64, 64; y = MappedSpacing(ξ -> ξ - 0.15 * sin(2π * ξ) / 2π))"),
])
def test_the_discretization_lays_out_the_cells(x, y, expected):
    assert f"disc = {expected}\n" in js.script(me.Options(x_spacing=x, y_spacing=y))


@pytest.mark.skipif(shutil.which("julia") is None, reason="Julia is not installed")
def test_julia_parses_every_distinct_script(tmp_path):
    studies = {js.study_script(solution, flow, scheme) for solution in js.STUDY_DISCRETIZATIONS
               for flow in js.STUDY_SOLUTIONS for scheme in ("rk3cn", "euler")}
    benchmarks = {js.benchmark_script("heated_cavity", 16, 1e3), js.benchmark_script("step", 8)}
    scripts = sorted(set(js.script(options) for options in covering()) | studies | benchmarks)
    for number, code in enumerate(scripts):
        (tmp_path / f"{number:05}.jl").write_text(code)
    parse = ('for f in readdir(ARGS[1]; join = true); e = Meta.parseall(read(f, String)); '
             'any(x -> x isa Expr && x.head in (:error, :incomplete), e.args) && '
             'println("unparsed ", f); end')
    found = subprocess.run(["julia", "--startup-file=no", "-e", parse, str(tmp_path)],
                           capture_output=True, text=True, timeout=600)
    assert found.returncode == 0, found.stderr
    assert found.stdout == ""


def test_a_script_for_ci_runs_on_a_coarse_grid_up_to_a_time():
    code = js.script(me.Options(x_spacing="both"), cells=16, tend=0.05)
    assert "disc = MAC2(16, 16; x = ClusteredSpacing(1.5))" in code
    assert "s = simulate(pb, disc, RK3CN(); tend = 0.05)" in code
    assert "tol =" not in code


def test_ci_runs_the_examples_and_every_line_of_every_script():
    chosen = write_scripts.selected()
    assert chosen[:len(me.EXAMPLES)] == list(me.EXAMPLES.values())
    assert len(set(chosen)) == len(chosen)
    run = set().union(*map(write_scripts.lines, chosen))
    # The candidates hold every line of the scripts of the covering setups, which have every
    # flow, and every kind of scalar, model and spacing, but those simulate refuses
    every = set().union(*(write_scripts.lines(options) for options in covering()
                          if not me.unsupported(options)))
    assert every <= set().union(*map(write_scripts.lines, write_scripts.candidates()))
    assert every <= run


def test_the_script_writer_writes_the_chosen_scripts(tmp_path):
    write_scripts.main(str(tmp_path / "scripts"))
    written = sorted((tmp_path / "scripts").iterdir())
    assert len(written) == len(write_scripts.selected())
    assert written[0].read_text() == js.script(me.EXAMPLES["Lid-driven cavity"], cells=16,
                                               tend=0.05)


def test_ci_writes_and_runs_the_scripts():
    workflow = (APP / ".github" / "workflows" / "ci.yml").read_text()
    assert "python julia/write_scripts.py scripts" in workflow
    assert "julia --project=julia julia/run_scripts.jl scripts" in workflow
    assert "! julia --project=julia julia/run_scripts.jl broken" in workflow


@pytest.mark.parametrize("name, cells, expected", [
    ("mac4", 64, "MAC4(64)"), ("dgsem", 64, "DGSEM(8, 8, 4)"), ("dgsem", 16, "DGSEM(2, 2, 4)"),
])
def test_each_discretization_is_built_in_the_script(name, cells, expected):
    code = js.script(me.Options(discretization=name), cells=cells)
    assert f"disc = {expected}\n" in code
    assert "beyond" not in code


def test_a_setup_beyond_its_discretization_says_so_in_its_script():
    options = me.Options(discretization="mac4", north="free_slip", scalar=True)
    code = js.script(options)
    before = code.split("disc = ", 1)[0]
    comment = before[before.index("# This setup is beyond"):].splitlines()
    assert " ".join(line.removeprefix("# ") for line in comment) == (
        "This setup is beyond the discretization: " + " ".join(me.unsupported(options)))


@pytest.mark.parametrize("scheme, constructor", [
    ("euler", "Euler()"), ("ab2", "AB2()"), ("rk3", "RK3()"), ("rk3cn", "RK3CN()"),
])
def test_the_script_steps_with_the_time_scheme(scheme, constructor):
    code = js.script(me.Options(time_scheme=scheme))
    assert f"s = simulate(pb, disc, {constructor}; tol = 1e-6)" in code


@pytest.mark.parametrize("scheme, constructor", [
    ("blend", "Blend(0.5)"), ("van_leer", "VanLeer()"), ("koren", "Koren()"),
    ("minmod", "Minmod()"), ("superbee", "Superbee()"), ("mc", "MC()"),
])
def test_mac2_convects_with_the_scheme(scheme, constructor):
    code = js.script(me.Options(convection=scheme))
    assert f"disc = MAC2(64, 64; scheme = {constructor})" in code
    stretched = js.script(me.Options(convection=scheme, y_spacing="south"))
    assert f"disc = MAC2(64, 64; scheme = {constructor},\n            y = " in stretched
    assert "scheme" not in js.script(me.Options()).split("disc = ")[1].split("\n")[0]


def test_ci_runs_no_setup_beyond_its_discretization():
    assert not any(me.unsupported(options) for options in write_scripts.selected())
    assert {options.discretization for options in write_scripts.selected()} == set(
        me.DISCRETIZATIONS)


# ── convergence studies ──────────────────────────────────────────────────────

def test_the_studies_are_the_verification_page_s():
    """As julia/results/slow/mms_space.jl runs them, for each study of mms_space.csv."""
    import validation as va
    space = va.read("mms_space.csv")
    assert set(js.STUDY_DISCRETIZATIONS) == set(space.column("solution"))
    assert set(js.STUDY_SOLUTIONS) == set(space.column("flow"))
    source = (APP / "julia" / "results" / "slow" / "mms_space.jl").read_text()
    for name, make in js.STUDY_DISCRETIZATIONS.items():
        degree = re.fullmatch(r"DGSEM p=(\d)", name)
        if degree:
            assert make == f"K -> DGSEM(K, {degree[1]})"
            assert "K -> DGSEM(K, p)" in source and "for p in (2, 3, 4)" in source
        else:
            assert make in source
    for problem in js.STUDY_SOLUTIONS.values():
        assert problem in source


@pytest.mark.parametrize("scheme, constructor", [("rk3cn", "RK3CN()"), ("euler", "Euler()")])
def test_a_study_s_script_runs_mms_convergence_on_coarser_grids(scheme, constructor):
    code = js.study_script("DGSEM p=3", "generic", scheme)
    assert "pb = ManufacturedSolution(Re = 10.0, generic = true)\n" in code
    assert ("study = mms_convergence(K -> DGSEM(K, 3), (2, 4, 8); pb,\n"
            f"                        ts = {constructor})\n") in code
    assert js.study_grids("MAC4") == (8, 16, 32)
    assert balanced(code)


# ── the gallery's benchmarks ─────────────────────────────────────────────────

SLOW = APP / "julia" / "results" / "slow"


def test_the_heated_cavity_s_benchmark_makes_the_gallery_s_calls():
    """As julia/results/slow/heated_cavity.jl runs it, each quantity under the name its
    table gives it."""
    import validation as va
    source = (SLOW / "heated_cavity.jl").read_text()
    code = js.benchmark_script("heated_cavity", 16, 1e5)
    assert 'include(joinpath(EXAMPLES, "differentially_heated_cavity", "helpers.jl"))' in source
    assert ('include(joinpath(pkgdir(IncompressibleCFD), "examples", "differentially_heated_cavity",\n'
            '                 "helpers.jl"))\n') in code
    assert "s = solve(Ra, N)" in source and "r = analyse(s, Ra)" in source
    assert "s = solve(1e5, 16)\nr = analyse(s, 1e5)\n" in code
    names = {name: field for field, name in re.findall(r':(\w+) => "(\w+)"', source)}
    assert dict(re.findall(r"(\w+) = r\.(\w+)", code)) == names
    assert set(names) == set(va.HEATED_QUANTITIES)
    assert balanced(code)


def test_the_step_s_benchmark_makes_the_gallery_s_calls():
    """As julia/results/slow/step_re800.jl runs it, each quantity under the name its table
    gives it."""
    import validation as va
    source = (SLOW / "step_re800.jl").read_text()
    code = js.benchmark_script("step", 8)
    assert 'include(joinpath(EXAMPLES, "backward_facing_step", "helpers.jl"))' in source
    assert "simulate(BackwardFacingStep(L = 30.0), MAC2(30N, N), RK3CN(); tol = 1e-6)" in source
    assert ("s = simulate(BackwardFacingStep(L = 30.0), MAC2(240, 8), RK3CN(); tol = 1e-6)\n"
            "r = analyse(s)\n") in code
    header = re.findall(r'"(\w+)"', re.search(r"POINT_HEADER = \[(.*?)\]", source, re.S)[1])
    fields = re.findall(r"\[r\.([\w.]+) for r in rs\]", source)
    assert dict(re.findall(r"(\w+) = r\.([\w.]+)", code)) == dict(zip(header[1:], fields))
    assert set(header[1:]) == set(va.STEP_POINTS | va.STEP_CENTRES)
    assert balanced(code)



_LOW_RE_CHANNEL = {"euler": "5e-6, maxit = 42_000_000", "ab2": "2.5e-6, maxit = 84_000_000",
                   "rk3": "2.5e-5, maxit = 8_400_000", "rk3cn": "0.05"}


@pytest.mark.parametrize("model, steps", [
    ("launder_sharma", _LOW_RE_CHANNEL), ("chien", _LOW_RE_CHANNEL),
    ("spalart_allmaras", _LOW_RE_CHANNEL),
    # k-ω's flow is steady by t ≈ 155, SST's by 145, where it takes ν + ν_t up to 143ν
    ("k_omega", {"euler": "5e-6, maxit = 47_000_000", "ab2": "2.5e-6, maxit = 93_000_000",
                 "rk3": "2.5e-5, maxit = 9_300_000", "rk3cn": "0.05"}),
    ("sst", {"euler": "5e-6, maxit = 44_000_000", "ab2": "2.5e-6, maxit = 87_000_000",
             "rk3": "2e-5, maxit = 11_000_000", "rk3cn": "0.05"}),
])
def test_the_channel_s_cells_that_resolve_its_sublayer_take_steps_of_their_own(model, steps):
    for x in ("uniform", "east"):
        for scheme, step in steps.items():
            options = me.Options(problem="turbulent_channel", viscosity=model, x_spacing=x,
                                 y_spacing="both", time_scheme=scheme)
            assert me.normalise(options) == options
            code = js.script(options)
            assert f"; dt = {step}, tol = 1e-6)" in code
            # RK3CN's says whose step it is
            assert ("the step of the package's example of the channel\n" in code) == (
                scheme == "rk3cn")


@pytest.mark.parametrize("model, ends", [("launder_sharma", "conducting"),
                                         ("spalart_allmaras", "insulated")])
def test_the_turbulent_tall_cavity_takes_the_package_s_example_s_cells_and_step(model, ends):
    code = js.script(me.Options(problem="heated_cavity", viscosity=model, ends=ends))
    conducting = ", ends = :conducting" if ends == "conducting" else ""
    assert ("pb = DifferentiallyHeatedCavity(Ra = 0.86e6, Pr = 0.71, H = 2180 / 76.2"
            f"{conducting})\npb = WithViscosity(pb, {me.TURBULENCE_TYPES[model]}())\n") in code
    assert ("disc = MAC2(32, 256; x = ClusteredSpacing(2.0),\n"
            "            y = ClusteredSpacing(2.0))\n") in code
    assert "s = simulate(pb, disc, RK3CN(); dt = 0.02, tol = 1e-6)\n" in code
    # and 8 × 64 cells on CI's 16
    assert "disc = MAC2(8, 64;" in js.script(me.Options(problem="heated_cavity", viscosity=model),
                                             cells=16)
    # Laminar, the cavity keeps de Vahl Davis's
    laminar = js.script(me.Options(problem="heated_cavity", ends="conducting"))
    assert ("pb = DifferentiallyHeatedCavity(Ra = 1e5, Pr = 0.71, H = 1.0, "
            "ends = :conducting)\n") in laminar



def test_a_phase_field_s_script_builds_its_problem_with_an_interface_two_cells_wide():
    code = js.script(me.Options(problem="static_drop", two_fluids=True, periodic=True))
    assert ("pb = StaticDrop(R = 0.25, L = 1.0, viscosity = 0.1, tension = 1.0,\n"
            "                width = 2 / 64, mobility = 1e-3, periodic = true,\n"
            "                fluids = TwoFluids(densities = (1.0, 0.1), viscosities = (0.1, 0.01)))"
            ) in code
    assert "disc = MAC2(64, 64)\n" in code
    assert "s = simulate(pb, disc, RK3CN(); tol = 1e-6)" in code
    bubble = js.script(me.Options(problem="rising_bubble"), cells=32)
    assert "pb = RisingBubble(case = 1, width = 2 / 32, mobility = 1e-6, gravity = 0.98)" in bubble
    assert "disc = MAC2(32, 64)\n" in bubble
    assert "s = simulate(pb, disc, RK3CN(); tend = 3.0)" in bubble
    assert "disc = MAC2(64, 192)\n" in js.script(me.Options(problem="capillary_wave"))
    taylor = js.script(me.Options(problem="rayleigh_taylor", time_scheme="ab2"))
    assert "disc = MAC2(64, 256)\n" in taylor
    assert "# Euler and AB2 convect φ by central differences" in taylor
    assert "# Euler and AB2" not in js.script(me.Options(problem="rayleigh_taylor",
                                                          time_scheme="ab2",
                                                          convection="van_leer"))


def test_a_volume_fraction_s_script_builds_its_problem_on_square_cells():
    drop = js.script(me.Options(problem="static_drop", interface="vof"))
    assert ("pb = StaticDrop(R = 0.25, L = 1.0, viscosity = 0.1, tension = 1.0,\n"
            "                vof = true)") in drop
    assert "pb = RisingBubble(case = 1, vof = true, gravity = 0.98)" in js.script(
        me.Options(problem="rising_bubble", interface="vof"))
    dam = js.script(me.Options(problem="dam_break"), cells=32)
    assert "pb = DamBreak(length = 5.0, height = 2.5, a = 0.05715, g = 9.81," in dam
    assert "disc = MAC2(32, 16)\n" in dam
    assert "s = simulate(pb, disc, RK3CN(); tend = 2.5)" in dam


def test_a_conservative_level_set_s_script_builds_its_problem():
    drop = js.script(me.Options(problem="static_drop", interface="level_set", periodic=True))
    assert ("pb = StaticDrop(R = 0.25, L = 1.0, viscosity = 0.1, tension = 1.0,\n"
            "                level_set = true, periodic = true)") in drop
    assert "pb = RisingBubble(case = 1, level_set = true, gravity = 0.98)" in js.script(
        me.Options(problem="rising_bubble", interface="level_set"))
    dam = js.script(me.Options(problem="dam_break", interface="level_set"))
    assert "σ = 0.0728, level_set = true)" in dam
    assert "and a conservative level set\n" in dam
