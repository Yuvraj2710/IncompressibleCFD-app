"""Running a setup in Julia through juliacall, as the run page does where the app runs
locally. The first tests run Python in place of Julia, in the thread Julia runs in. The
others need juliacall (requirements-local.txt) and skip themselves without it, as in CI's
Tests job; its Julia job installs juliacall and runs them. The first of them starts Julia,
and the first ever installs the package into juliacall's environment too, which takes
minutes, as does updating it where its master has moved on.
"""

import dataclasses
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import julia_script as js
import live_run
import model_equations as me
import validation as va

julia = pytest.mark.skipif(not live_run.available(),
                           reason="needs juliacall, from requirements-local.txt")

#: A run that starts Julia, in a script of Python's.
FIRST_RUN = ("live_run.run('using IncompressibleCFD\\n"
             "s = simulate(LidDrivenCavity(Re = 100.0), MAC2(8), RK3CN(); tend = 0.1)')")


# ── in place of Julia ────────────────────────────────────────────────────────

def test_what_a_run_needs_installs_with_what_the_app_needs():
    assert live_run.INSTALL == "pip install -r requirements-local.txt"
    wanted = [line for line in (APP / "requirements-local.txt").read_text().splitlines()
              if line and not line.startswith("#")]
    assert wanted == ["-r requirements.txt", "juliacall"]
    assert "juliacall" not in (APP / "requirements.txt").read_text()


def test_every_call_runs_in_the_one_thread_julia_runs_in():
    names = [live_run._in_julia(lambda: threading.get_ident())]
    other = threading.Thread(target=lambda: names.append(
        live_run._in_julia(lambda: threading.get_ident())))
    other.start()
    other.join()
    assert names[0] == names[1] != threading.get_ident()
    assert live_run._in_julia(lambda: threading.current_thread().name) == "julia"
    assert live_run._in_julia(lambda: threading.current_thread().daemon)


def test_a_call_raises_what_it_raised():
    with pytest.raises(ZeroDivisionError):
        live_run._in_julia(lambda: 1 / 0)
    assert live_run._in_julia(lambda: 42) == 42


def busy():
    """Keeps the thread Julia runs in busy until the event it gives back is set."""
    free = threading.Event()
    started = threading.Event()
    threading.Thread(target=live_run._in_julia,
                     args=(lambda: (started.set(), free.wait(10)),)).start()
    started.wait(10)
    return free


def test_a_call_not_begun_in_time_is_dropped():
    called = []
    free = busy()
    try:
        with pytest.raises(TimeoutError):
            live_run._in_julia(lambda: called.append("late"), timeout=0.1)
    finally:
        free.set()
    assert live_run._in_julia(lambda: "next") == "next"
    assert called == []


class Answer(SimpleNamespace):
    """Julia's answer to a run, as juliacall hands it over."""


def answering(monkeypatch, answer=None, error=None):
    """app_run, app_study and app_benchmark in place of Julia's: what they answer, or
    raise."""
    def app_run(script):
        if error is not None:
            raise error
        return answer
    entry = SimpleNamespace(_jl_call_nogil=app_run)
    monkeypatch.setattr(live_run, "_runner",
                        lambda: SimpleNamespace(run=entry, study=entry, benchmark=entry))


def an_answer(fields=None, history=None, walls=None) -> Answer:
    return Answer(failure=None, steps=274, t=22.25, residual=9.8e-7, divergence=8.9e-16,
                  seconds=3.2, printed="steps: 274\n", cavity=100.0, yu=(0.25, 0.75),
                  u_cl=(-0.2, 0.3), xv=(0.25, 0.75), v_cl=(0.1, -0.1), fields=fields,
                  history=history, walls=walls)


def test_a_run_reads_julia_s_answer_into_python_s_values(monkeypatch):
    # Fields on two cells along x and one along y, with a scalar c
    answering(monkeypatch, an_answer(Answer(
        x=(0, 0.5, 1), y=(0, 1), u=((1,), (2,)), v=((3,), (4,)), p=((5,), (6,)),
        solid=((False,), (True,)), sampled=False, names=("c",), scalars=(((7,), (8,)),))))
    run = live_run.run("the script")
    assert dataclasses.replace(run, fields=None) == live_run.Result(
        274, 22.25, 9.8e-7, 8.9e-16, 3.2, "steps: 274\n", 100.0, [0.25, 0.75], [-0.2, 0.3],
        [0.25, 0.75], [0.1, -0.1])
    fields = run.fields
    assert fields.x.tolist() == [0, 0.5, 1] and fields.y.tolist() == [0, 1]
    assert [a.tolist() for a in (fields.u, fields.v, fields.p, fields.solid)] == [
        [[1], [2]], [[3], [4]], [[5], [6]], [[False], [True]]]
    assert fields.u.dtype == float and fields.solid.dtype == bool
    assert not fields.sampled
    assert {name: values.tolist() for name, values in fields.scalars.items()} == {"c": [[7], [8]]}


def test_a_run_of_a_state_the_app_does_not_read_has_no_fields(monkeypatch):
    answering(monkeypatch, an_answer(fields=None))
    assert live_run.run("the script").fields is None


@pytest.mark.parametrize("tol", [1e-6, None])
def test_a_run_reads_its_history(monkeypatch, tol):
    answering(monkeypatch, an_answer(history=Answer(steps=(2, 3), residuals=(0.5, 0.25),
                                                    tol=tol)))
    history = live_run.run("the script").history
    assert history.steps.tolist() == [2, 3] and history.residuals.tolist() == [0.5, 0.25]
    assert history.steps.dtype == int and history.tol == tol


def test_a_run_without_simulate_has_no_history(monkeypatch):
    answering(monkeypatch, an_answer(history=None))
    assert live_run.run("the script").history is None


def test_a_run_reads_its_walls(monkeypatch):
    answering(monkeypatch, an_answer(walls=Answer(
        gradients=[Answer(name="T", side="west", s=(0.25, 0.75), values=(1, 2), mean=1.5),
                   Answer(name="T", side="east", s=(0.25, 0.75), values=(-1, -2), mean=-1.5)],
        stress=[Answer(side="south", s=(0.5,), values=(float("nan"),))], why=None)))
    walls = live_run.run("the script").walls
    assert list(walls.gradients) == ["T"]
    west, east = walls.gradients["T"]
    assert (west.side, west.s.tolist(), west.values.tolist(), west.mean) == (
        "west", [0.25, 0.75], [1, 2], 1.5)
    assert west.values.dtype == float and east.mean == -1.5
    [south] = walls.stress
    assert south.side == "south" and np.isnan(south.values).all() and south.mean is None
    assert walls.why is None


def test_a_run_without_a_shear_stress_reads_why(monkeypatch):
    answering(monkeypatch, an_answer(walls=Answer(gradients=[], stress=None, why="dgsem")))
    assert live_run.run("the script").walls == live_run.Walls({}, None, "dgsem")


def test_a_run_without_a_problem_has_no_walls(monkeypatch):
    answering(monkeypatch, an_answer(walls=None))
    assert live_run.run("the script").walls is None


def test_a_study_reads_julia_s_answer_into_python_s_values(monkeypatch):
    answering(monkeypatch, Answer(failure=None, seconds=4.5, printed="n: (8, 16)\n", ns=(8, 16),
                                  velocity=(0.1, 0.025), pressure=(0.4, 0.1)))
    assert live_run.study("the script") == live_run.Study([8, 16], [0.1, 0.025], [0.4, 0.1],
                                                          4.5, "n: (8, 16)\n")


def test_a_study_julia_stopped_raises_its_message_and_what_it_printed(monkeypatch):
    answering(monkeypatch, Answer(failure="LoadError: oops", printed="before\n"))
    with pytest.raises(live_run.RunError, match="LoadError: oops") as raised:
        live_run.study("the script")
    assert raised.value.printed == "before\n"


def test_a_benchmark_reads_julia_s_answer_into_python_s_values(monkeypatch):
    answering(monkeypatch, Answer(failure=None, seconds=2.5, printed="Nu = 1.12\n",
                                  names=("Nu", "Nu_max_y"), values=(1.12, 0.0938)))
    assert live_run.benchmark("the script") == live_run.Benchmark(
        {"Nu": 1.12, "Nu_max_y": 0.0938}, 2.5, "Nu = 1.12\n")


def test_a_benchmark_julia_stopped_raises_its_message_and_what_it_printed(monkeypatch):
    answering(monkeypatch, Answer(failure="LoadError: oops", printed="before\n"))
    with pytest.raises(live_run.RunError, match="LoadError: oops") as raised:
        live_run.benchmark("the script")
    assert raised.value.printed == "before\n"


def test_a_run_julia_stopped_raises_its_message_and_what_it_printed(monkeypatch):
    answering(monkeypatch, Answer(failure="LoadError: …", printed="before\n"))
    with pytest.raises(live_run.RunError, match="LoadError: …") as raised:
        live_run.run("the script")
    assert raised.value.printed == "before\n"


class JuliaError(Exception):
    """juliacall's error, which holds a Julia value."""


def test_julia_s_own_error_leaves_as_a_run_error_and_any_other_as_it_is(monkeypatch):
    monkeypatch.setitem(sys.modules, "juliacall", SimpleNamespace(JuliaError=JuliaError))
    answering(monkeypatch, error=JuliaError("MethodError: …"))
    with pytest.raises(live_run.RunError, match="MethodError: …") as raised:
        live_run.run("the script")
    assert raised.value.__context__ is None         # nothing of the Julia error stays
    answering(monkeypatch, error=RuntimeError("could not install Julia"))
    with pytest.raises(RuntimeError, match="could not install Julia"):
        live_run.run("the script")


def juliacall_exiting(monkeypatch):
    """juliacall with the library it calls Julia's exit from: the threads that called it."""
    called = []

    def jl_atexit_hook(exitcode):
        called.append(threading.current_thread().name)

    lib = SimpleNamespace(jl_atexit_hook=jl_atexit_hook)
    monkeypatch.setitem(sys.modules, "juliacall", SimpleNamespace(CONFIG={"lib": lib}))
    return lib, called


def test_julia_s_exit_runs_in_its_thread_and_juliacall_s_then_does_nothing(monkeypatch):
    lib, called = juliacall_exiting(monkeypatch)
    live_run._stop_julia()
    assert called == ["julia"]
    assert lib.jl_atexit_hook is live_run._stopped
    lib.jl_atexit_hook(0)                             # juliacall's own exit
    assert called == ["julia"]


def test_python_s_exit_waits_for_a_run_no_longer_than_it_has_to(monkeypatch):
    lib, called = juliacall_exiting(monkeypatch)
    monkeypatch.setattr(live_run, "EXIT_WAIT", 0.1)
    free = busy()
    try:
        live_run._stop_julia()
    finally:
        free.set()
    assert lib.jl_atexit_hook is live_run._stopped
    live_run._in_julia(lambda: None)                # the dropped exit does not run later
    assert called == []


# ── the package's commit ─────────────────────────────────────────────────────

#: An entry of a manifest of juliacall's environment, as Pkg writes it.
MANIFEST = """[[deps.IncompressibleCFD]]
deps = ["FFTW", "LinearAlgebra"]
git-tree-sha1 = "{tree}"
repo-rev = "master"
repo-url = "https://github.com/Yuvraj2710/IncompressibleCFD"
uuid = "{uuid}"
version = "0.6.0"
"""


def installed(project: Path, tree: str, uuid: str = live_run.PACKAGE["uuid"]) -> None:
    (project / "Manifest.toml").write_text(MANIFEST.format(tree=tree, uuid=uuid))


def test_the_installed_tree_is_the_one_the_manifest_records(tmp_path):
    assert live_run.installed_tree(tmp_path) is None        # before the first run
    installed(tmp_path, "4c844de")
    assert live_run.installed_tree(tmp_path) == "4c844de"
    installed(tmp_path, "4c844de", uuid="another package's")
    assert live_run.installed_tree(tmp_path) is None


class Reply:
    """A stand-in for what urlopen answers."""

    def __init__(self, body: bytes):
        self.body = body

    def read(self, *args) -> bytes:
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *raised):
        return False


def test_the_master_s_trees_are_those_github_gives_the_newest_first(monkeypatch):
    asked = []

    def urlopen(request, timeout):
        asked.append(request.full_url)
        return Reply(json.dumps([{"sha": f"commit {tree}", "commit": {"tree": {"sha": tree}}}
                                  for tree in ("c", "b", "a")]).encode())
    monkeypatch.setattr(live_run.urllib.request, "urlopen", urlopen)
    assert live_run.master_trees() == ["c", "b", "a"]
    assert asked == ["https://api.github.com/repos/Yuvraj2710/IncompressibleCFD/commits"
                     "?sha=master&per_page=100"]


@pytest.mark.parametrize("answer", [
    OSError("offline"),
    b"not JSON",
    json.dumps({"message": "API rate limit exceeded"}).encode(),
])
def test_the_master_s_trees_are_unknown_where_github_does_not_give_them(monkeypatch, answer):
    def urlopen(request, timeout):
        if isinstance(answer, Exception):
            raise answer
        return Reply(answer)
    monkeypatch.setattr(live_run.urllib.request, "urlopen", urlopen)
    assert live_run.master_trees() is None


@pytest.mark.parametrize("tree, trees, expected", [
    ("c", ["c", "b", "a"], 0),
    ("a", ["c", "b", "a"], 2),
    ("z", ["c", "b", "a"], 3),          # older than all the API gives
    (None, ["c", "b", "a"], None),
    ("c", None, None),
    ("c", [], None),
])
def test_how_far_the_installed_tree_is_behind_the_master(tree, trees, expected):
    assert live_run.behind(tree, trees) == expected


@pytest.mark.parametrize("tree, trees, updates", [
    ("c", ["c", "b", "a"], 0),
    ("b", ["c", "b", "a"], 1),
    ("b", None, 0),                     # GitHub out of reach
    (None, ["c", "b", "a"], 0),         # before the first run installs it
])
def test_the_first_run_updates_a_package_behind_its_master(tmp_path, monkeypatch, tree, trees,
                                                           updates):
    if tree is not None:
        installed(tmp_path, tree)
    monkeypatch.setattr(live_run, "master_trees", lambda: trees)
    updated = []
    juliapkg = SimpleNamespace(project=lambda: str(tmp_path),
                               update=lambda: updated.append(True))
    live_run._update(juliapkg)
    assert len(updated) == updates


# ── in Julia ─────────────────────────────────────────────────────────────────

@julia
def test_a_coarse_cavity_runs_to_a_steady_state_as_the_package_scores_it():
    run = live_run.run(js.script(me.Options(), cells=16))
    assert run.steps > 0
    assert run.residual <= 1e-6
    assert run.divergence < 1e-12
    assert run.cavity == 100.0
    assert run.printed.startswith(f"steps: {run.steps}, ")
    # As far from Ghia, Ghia & Shin's profiles as the gallery's run on as many cells, which
    # went on to a residual of 1e-9; the walls' values close the profiles, as there
    ghia = va.cavity_profiles(100)
    du, dv = va.deviations(va.Profiles(
        [0.0, *run.y, 1.0], [0.0, *run.u, 1.0], [0.0, *run.x, 1.0], [0.0, *run.v, 0.0],
        ghia.reference_y, ghia.reference_u, ghia.reference_x, ghia.reference_v, ghia.source))
    scored = va.rows(va.read("cavity_re100_deviations.csv"), solution="MAC2 N=16")[0]
    assert max(map(abs, du)) == pytest.approx(scored["u"], abs=1e-5)
    assert max(map(abs, dv)) == pytest.approx(scored["v"], abs=1e-5)


@julia
def test_the_coarse_cavity_s_fields_are_on_its_cells():
    fields = live_run.run(js.script(me.Options(), cells=16)).fields
    assert np.allclose(fields.x, np.linspace(0, 1, 17))
    assert np.allclose(fields.y, np.linspace(0, 1, 17))
    assert fields.u.shape == fields.v.shape == fields.p.shape == fields.solid.shape == (16, 16)
    assert not fields.solid.any() and not fields.sampled and fields.scalars == {}
    # The lid drags the fluid beneath it to the east, which turns down the east wall
    assert (fields.u[:, -1] > 0).all() and (fields.v[-1, 2:-2] < 0).all()


#: A run of the cavity, Lx × Ly = 2 × 1, with a scalar c, on a discretization.
CAVITY_WITH_A_SCALAR = """using IncompressibleCFD
c = Scalar(diffusivity = 0.01, bcs = (west = Dirichlet(0.0), east = Dirichlet(0.0),
                                      south = Dirichlet(0.0), north = Dirichlet(0.0)))
pb = WithScalars(LidDrivenCavity(Re = 100.0, Lx = 2.0, Ly = 1.0), (; c))
s = simulate(pb, {}, RK3CN(); tend = 0.01)
st = s.state
"""


@julia
def test_a_mac_run_s_fields_are_its_state_on_its_cells():
    # A state of values that tell its arrays' indices apart, on cells crowded toward the
    # south and north walls
    run = live_run.run(CAVITY_WITH_A_SCALAR.format("MAC2(8, 4; y = ClusteredSpacing(1.5))") + """
st.U .= [i + 10j for i in axes(st.U, 1), j in axes(st.U, 2)]
st.V .= [i - 10j for i in axes(st.V, 1), j in axes(st.V, 2)]
st.P .= [100i + j for i in axes(st.P, 1), j in axes(st.P, 2)]
st.C.c .= [i * j for i in axes(st.C.c, 1), j in axes(st.C.c, 2)]
""")
    fields = run.fields
    assert np.allclose(fields.x, np.linspace(0, 2, 9))
    ξ = np.linspace(0, 1, 5)
    assert np.allclose(fields.y, (1 + np.tanh(1.5 * (2 * ξ - 1)) / np.tanh(1.5)) / 2)
    # Cell (a, b) counts from 0, Julia's arrays from 1, and U and V have a ghost layer
    # across their faces; u and v are the means of the faces either side of a cell
    a, b = np.meshgrid(np.arange(8), np.arange(4), indexing="ij")
    assert np.array_equal(fields.u, a + 1.5 + 10 * (b + 2))
    assert np.array_equal(fields.v, a + 2 - 10 * (b + 1.5))
    assert np.array_equal(fields.p, 100 * (a + 1) + b + 1)
    assert np.array_equal(fields.scalars["c"], (a + 2) * (b + 2))
    assert not fields.solid.any() and not fields.sampled


@julia
def test_a_run_s_solid_cells_are_marked():
    # Solid blocks need an open side, and an explicit time scheme
    script = js.script(me.Options(east="outflow", time_scheme="rk3"), cells=8, tend=0.01)
    run = live_run.run(script.replace(
        "\ndisc = ", "\npb = WithSolids(pb, SolidBlock((0.0, 0.5), (0.0, 0.25)))\ndisc = "))
    solid = np.zeros((8, 8), dtype=bool)
    solid[:4, :2] = True                    # the cells west of x = 1/2 and south of y = 1/4
    assert np.array_equal(run.fields.solid, solid)
    # The shear stress on the walls, the east side being open, but at the nodes between cells
    # of which one is solid: along the south wall up to x = 1/2, along the west up to y = 1/4
    stress = {side.side: np.isnan(side.values).tolist() for side in run.walls.stress}
    assert stress == {"south": [True] * 4 + [False] * 3, "north": [False] * 7,
                      "west": [True] * 2 + [False] * 5}


@julia
def test_the_step_s_inlet_channel_runs_with_the_block_below_it_solid():
    # The model equations page's script for the step with Erturk's inlet channel, on the run
    # page's 16 cells: 4 across the channel, and as many along each unit of its 40
    options = me.normalise(me.Options(problem="step", inlet=True))
    run = live_run.run(js.script(options, cells=16, tend=0.01))
    assert np.allclose(run.fields.x, np.linspace(0, 40, 161))
    assert np.allclose(run.fields.y, np.linspace(0, 1, 5))
    solid = np.zeros((160, 4), dtype=bool)
    solid[:40, :2] = True                   # the block, 10 long and half the channel high
    assert np.array_equal(run.fields.solid, solid)
    # The walls are the channel's floor and ceiling, not the sides the flow enters and leaves
    # by; along the floor, the stress is not taken beside the block
    stress = {side.side: np.isnan(side.values).tolist() for side in run.walls.stress}
    assert stress == {"south": [True] * 40 + [False] * 119, "north": [False] * 159}


@julia
def test_a_dgsem_run_s_fields_are_its_polynomials_at_the_centres_of_equal_cells():
    # Polynomials of the elements' degrees: 3 for the velocity and the scalar, 2 for the
    # pressure, which lives on Gauss nodes of its own
    run = live_run.run(CAVITY_WITH_A_SCALAR.format("DGSEM(2, 1, 3)") + """
m = st.mesh
st.U .= [x^2 + y for x in m.x.x, y in m.y.x]
st.V .= [x * y^3 for x in m.x.x, y in m.y.x]
st.P .= [x * y - 3y^2 for x in m.x.xp, y in m.y.xp]
st.C.c .= [x^3 - y for x in m.x.x, y in m.y.x]
""")
    fields = run.fields
    # Twice as many cells as pressure nodes along each direction: 2 × 3 along x, 1 × 3 along y
    assert np.allclose(fields.x, np.linspace(0, 2, 13))
    assert np.allclose(fields.y, np.linspace(0, 1, 7))
    x, y = np.meshgrid((fields.x[1:] + fields.x[:-1]) / 2, (fields.y[1:] + fields.y[:-1]) / 2,
                       indexing="ij")
    assert np.allclose(fields.u, x**2 + y, atol=1e-12)
    assert np.allclose(fields.v, x * y**3, atol=1e-12)
    assert np.allclose(fields.p, x * y - 3 * y**2, atol=1e-12)
    assert np.allclose(fields.scalars["c"], x**3 - y, atol=1e-12)
    assert not fields.solid.any() and fields.sampled


#: Couette flow, steady from the start: u = y between a wall at rest and one sliding at
#: unit speed, ν = 0.1, carrying c = 1 - y between the walls, on a discretization.
COUETTE = """using IncompressibleCFD
c = Scalar(diffusivity = 0.1, bcs = (south = Dirichlet(1.0), east = Periodic(),
                                     north = Dirichlet(0.0), west = Periodic()),
           initial = (x, y) -> 1 - y)
pb = WithScalars(CouetteFlow(Re = 10.0, A = 0.0), (; c))
s = simulate(pb, {}, RK3CN(); tend = 0.1)
"""


@julia
@pytest.mark.parametrize("discretization", ["MAC2(8)", "DGSEM(2, 2, 4)"])
def test_the_walls_of_a_steady_couette_flow_are_exact(discretization):
    # The schemes keep the linear profiles exactly: along the outward normals, c's derivative
    # is 1 on the south wall and -1 on the north, and the shear stress ν ∂u/∂y pushes the
    # south wall along x and holds the north one back
    walls = live_run.run(COUETTE.format(discretization)).walls
    [south, north] = walls.gradients["c"]               # the periodic sides have none
    assert (south.side, north.side) == ("south", "north")
    assert np.allclose(south.values, 1, atol=1e-12) and np.allclose(north.values, -1, atol=1e-12)
    assert south.mean == pytest.approx(1, abs=1e-12)
    assert north.mean == pytest.approx(-1, abs=1e-12)
    if discretization.startswith("MAC2"):
        # At the centres of the cells beside the walls, and at the nodes between them
        assert np.allclose(south.s, np.arange(1, 16, 2) / 16)
        [lower, upper] = walls.stress
        assert (lower.side, upper.side) == ("south", "north")
        assert np.allclose(lower.s, np.arange(1, 8) / 8)
        assert np.allclose(lower.values, 0.1, atol=1e-12)
        assert np.allclose(upper.values, -0.1, atol=1e-12)
    else:
        # At each element's nodes along the side, which meet at x = 1/2
        assert len(south.s) == 10 and (south.s[0], south.s[-1]) == (0, 1)
        assert walls.stress is None and walls.why == "dgsem"


@julia
def test_the_heated_cavity_s_walls_give_the_gallery_s_nusselt_number():
    # The gallery's run at Ra = 10³ on 32 × 32 cells, as julia/results/slow/heated_cavity.jl
    # makes it: the hot wall's average Nusselt number, which the cold wall's balances
    run = live_run.run("""using IncompressibleCFD
pb = DifferentiallyHeatedCavity(Ra = 1e3, Pr = 0.71)
s = simulate(pb, MAC2(32), RK3CN(); tol = 1e-7)
""")
    sides = {side.side: side for side in run.walls.gradients["T"]}
    assert list(sides) == ["south", "east", "north", "west"]
    table = va.read("heated_cavity.csv")
    [nu] = va.rows(table, Ra=1e3, solution="MAC2 N=32", quantity="Nu")
    assert sides["west"].mean == pytest.approx(nu["value"], rel=1e-8)
    assert sides["east"].mean == pytest.approx(-nu["value"], rel=1e-8)
    # The largest at a cell, a little short of the peak between them, which the gallery finds
    [peak] = va.rows(table, Ra=1e3, solution="MAC2 N=32", quantity="Nu_max")
    assert sides["west"].values.max() == pytest.approx(peak["value"], rel=1e-3)
    # The insulated walls let no heat through
    assert np.allclose(sides["south"].values, 0, atol=1e-14)
    assert np.allclose(sides["north"].values, 0, atol=1e-14)
    assert [side.side for side in run.walls.stress] == ["south", "east", "north", "west"]


@julia
def test_a_fluid_whose_viscosity_varies_has_no_shear_stress():
    walls = live_run.run(js.script(me.Options(viscosity="power_law"), cells=8, tend=0.05)).walls
    assert walls == live_run.Walls({}, None, "viscosity")


@julia
def test_a_turbulent_run_has_the_shear_stress_of_its_walls():
    # The k-ε model's wall functions give the stress on the cavity's walls, and the lid's
    run = live_run.run(js.script(me.Options(viscosity="k_epsilon"), cells=8, tend=0.05))
    assert run.walls.why is None
    assert [side.side for side in run.walls.stress] == ["south", "east", "north", "west"]
    assert all(np.isfinite(side.values).all() for side in run.walls.stress)
    assert np.abs(run.walls.stress[2].values).max() > 0


@julia
@pytest.mark.parametrize("model", me.LOW_RE_MODELS)
def test_a_low_reynolds_number_run_has_the_shear_stress_of_its_walls(model):
    # k vanishes on the walls, where the stress is the viscous one
    run = live_run.run(js.script(me.Options(viscosity=model), cells=8, tend=0.05))
    assert run.walls.why is None
    assert [side.side for side in run.walls.stress] == ["south", "east", "north", "west"]
    assert all(np.isfinite(side.values).all() for side in run.walls.stress)
    assert np.abs(run.walls.stress[2].values).max() > 0


@julia
def test_a_run_s_history_ends_at_the_residual_it_stopped_at():
    run = live_run.run(js.script(me.Options(), cells=16))
    history = run.history
    assert history.steps.tolist() == list(range(2, run.steps + 1))
    assert (history.residuals > 0).all()
    assert history.residuals[-1] == pytest.approx(run.residual, rel=1e-10)
    assert history.tol == float(js.TOLERANCE)
    assert history.residuals[-2] > history.tol >= history.residuals[-1]


@julia
def test_the_script_s_own_callback_runs_and_its_last_run_is_the_one_recorded():
    run = live_run.run("""using IncompressibleCFD
seen = Int[]
first = simulate(LidDrivenCavity(Re = 10.0), MAC2(8), RK3CN(); dt = 0.01, tend = 0.05)
s = simulate(LidDrivenCavity(Re = 10.0), MAC2(8), RK3CN(); dt = 0.01, tend = 0.1,
             callback = (state, t, it) -> push!(seen, it))
print(seen)
""")
    assert run.printed == str(list(range(1, 11)))
    assert run.steps == 10
    assert run.history.steps.tolist() == list(range(2, 11))
    assert run.history.residuals[-1] == pytest.approx(run.residual, rel=1e-10)
    assert run.history.tol is None


@julia
def test_a_run_s_history_takes_its_scalars_in():
    # The lid at rest: only the scalar, warm on the west wall, changes
    run = live_run.run("""using IncompressibleCFD
c = Scalar(diffusivity = 0.01, bcs = (west = Dirichlet(1.0), east = Dirichlet(0.0),
                                      south = Neumann(), north = Neumann()))
pb = WithScalars(LidDrivenCavity(Re = 100.0, ulid = 0.0), (; c))
s = simulate(pb, MAC2(8), RK3CN(); dt = 0.01, tend = 0.1)
""")
    assert (run.history.residuals > 0).all()
    assert run.history.residuals[-1] == pytest.approx(run.residual, rel=1e-10)
    assert np.abs(run.fields.u).max() == 0


@julia
def test_a_study_of_mac2_finds_the_verification_page_s_errors():
    found = live_run.study(js.study_script("MAC2 central", "default"))
    assert found.ns == [8, 16, 32]
    assert found.printed.startswith("n: (8, 16, 32), velocity errors: ")
    # The verification page's run on the grids both have: the same calls, the same errors
    space = va.read("mms_space.csv")
    for n, u, p in zip(found.ns, found.velocity, found.pressure):
        if n == 8:
            continue
        [row] = va.rows(space, solution="MAC2 central", flow="default", n=n)
        assert u == pytest.approx(row["velocity"], rel=1e-9)
        assert p == pytest.approx(row["pressure"], rel=1e-9)
    assert va.observed(found.ns, found.velocity) == pytest.approx([1.96, 1.98], abs=0.01)


@julia
def test_a_script_without_a_study_says_so():
    with pytest.raises(live_run.RunError, match="The script sets no study"):
        live_run.study("x = 1")
    with pytest.raises(live_run.RunError, match="The script's study is no study"):
        live_run.study("study = 3")


@julia
def test_the_heated_cavity_s_benchmark_finds_the_gallery_s_quantities():
    # On the gallery's coarsest grid at Ra = 10³: the same calls, the same quantities
    found = live_run.benchmark(js.benchmark_script("heated_cavity", 32, 1e3))
    assert list(found.quantities) == list(va.HEATED_QUANTITIES)
    table = va.read("heated_cavity.csv")
    for quantity, value in found.quantities.items():
        gallery = va.value(table, Ra=1e3, solution="MAC2 N=32", quantity=quantity)
        assert value == pytest.approx(gallery, rel=1e-8, abs=1e-10), quantity
    assert found.printed.startswith("psi_mid = ")


@julia
def test_the_step_s_benchmark_finds_the_gallery_s_points():
    # On the gallery's coarsest grid, 480 × 16 cells: the same calls, the same points and
    # eddies' centres
    found = live_run.benchmark(js.benchmark_script("step", 16))
    assert list(found.quantities) == list(va.STEP_POINTS | va.STEP_CENTRES)
    [gallery] = va.rows(va.read("step_re800_points.csv"), solution="MAC2 N=16")
    for name, value in found.quantities.items():
        assert value == pytest.approx(gallery[name], rel=1e-8, abs=1e-10), name


@julia
def test_a_script_without_a_benchmark_says_so():
    with pytest.raises(live_run.RunError, match="The script sets no benchmark"):
        live_run.benchmark("x = 1")
    with pytest.raises(live_run.RunError, match="The script's benchmark is no set of named"):
        live_run.benchmark("benchmark = (Nu = \"high\",)")


@julia
def test_a_run_up_to_a_time_ends_at_it():
    run = live_run.run(js.script(me.Options(), cells=8, tend=0.5))
    assert run.t == pytest.approx(0.5, abs=1e-12)


@julia
def test_each_run_has_a_module_of_its_own():
    script = js.script(me.Options(east="outflow"), cells=8, tend=0.05)
    assert "struct Setup <: Problem" in script
    for _ in range(2):                              # each defines its own Setup
        run = live_run.run(script)
        assert run.cavity is None
        assert run.t == pytest.approx(0.05)


@julia
def test_a_script_s_module_includes_and_evaluates_as_main_does(tmp_path):
    (tmp_path / "helpers.jl").write_text("cells() = 8\n")
    run = live_run.run(f"""using IncompressibleCFD
include("{tmp_path / 'helpers.jl'}")
eval(:(tend = 0.05))
s = simulate(LidDrivenCavity(Re = 100.0), MAC2(cells()), RK3CN(); tend)
""")
    assert run.t == pytest.approx(0.05)
    assert run.fields.u.shape == (8, 8)


@julia
def test_a_script_that_fails_gives_julia_s_message_and_what_it_printed():
    with pytest.raises(live_run.RunError) as raised:
        live_run.run('println("before")\nx = undefined_name\n')
    message = str(raised.value)
    assert message.startswith("LoadError: UndefVarError: `undefined_name` not defined")
    assert message.endswith("in expression starting at setup.jl:2")
    assert "Stacktrace" not in message
    assert raised.value.printed == "before\n"


@julia
@pytest.mark.parametrize("script, message", [
    ("x = 1", "The script sets no run s = simulate"),
    ("s = 3", "The script's s is no run of simulate"),
])
def test_a_script_without_a_run_says_so(script, message):
    with pytest.raises(live_run.RunError, match=message):
        live_run.run(script)


@julia
def test_the_run_page_runs_a_coarse_cavity():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=600).run()
    at = at.switch_page("run_page.py").run()
    at.main.button[0].click().run()
    assert not at.exception
    metrics = {metric.label: metric.value for metric in at.metric}
    assert int(metrics["Steps"]) > 0
    assert float(metrics["Residual"]) <= 1e-6
    # The history, the profiles, two maps, and the shear stress on two pairs of walls
    assert len(at.main.get("vega_lite_chart")) == 7
    assert any(caption.value.startswith("The cavity of the **Lid-driven cavity** page at Re = 100")
               for caption in at.main.caption)
    assert any(caption.value.startswith("The speed |u| on the run's 16 × 16 cells: ")
               for caption in at.main.caption)
    assert any(caption.value.startswith("The shear stress the fluid exerts on the south and "
                                        "north walls, positive along x")
               for caption in at.main.caption)


def python(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", f"import live_run\n{code}"], cwd=APP,
                          capture_output=True, text=True, timeout=600)


@julia
def test_python_leaves_once_julia_has_run():
    # juliacall's own exit, from the main thread, would wait for Julia's scheduler forever
    done = python(f"{FIRST_RUN}\nprint('ran')")
    assert done.returncode == 0, done.stderr
    assert done.stdout == "ran\n"


@julia
def test_python_leaves_during_a_run_without_waiting_for_its_end():
    # A run of minutes, in a thread of its own; the time Python leaves at goes to stderr,
    # since what a script prints during a run goes to the run
    long = js.script(me.Options(), cells=64, tend=200.0)
    done = python(f"import sys, threading, time\n{FIRST_RUN}\n"
                  f"threading.Thread(target=live_run.run, args=({long!r},), daemon=True).start()\n"
                  "time.sleep(1)\nprint(time.time(), file=sys.stderr)")
    assert done.returncode == 0, done.stderr
    leaving = float(done.stderr.strip().splitlines()[-1])
    assert time.time() - leaving < live_run.EXIT_WAIT + 10
