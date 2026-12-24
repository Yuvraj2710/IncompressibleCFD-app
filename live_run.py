"""Running a setup's Julia script with the package, through juliacall, where the app runs
locally, and a convergence study's or a benchmark's of the gallery. Julia does not run in the
browser: the site leaves this out, with the page that runs it (run_page.py).

juliacall (requirements-local.txt) keeps a Julia environment of its own, into which the
first run adds the package at its master branch, the one the app documents; the Julia it
runs is one it finds or installs. juliapkg keeps the commit it installed from then on, so
the first run of each start of the app updates it where the master has moved on, as
GitHub's API says.

Julia runs in one thread of its own, which starts it. Streamlit runs each rerun of a page
in a thread of its own, and Julia, run from several threads, needs a handling of signals
that takes Python's away (PythonCall's documentation, under Multi-threading). No Julia
value leaves that thread, since freeing one runs Julia too. A run unlocks Python's GIL
while Julia works, so that the app goes on answering meanwhile.
"""

from __future__ import annotations

import atexit
import ctypes
import importlib.util
import json
import queue
import sys
import threading
import tomllib
import urllib.request
from concurrent.futures import Future
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

#: The package, as the app's Julia project takes it (julia/Project.toml).
PACKAGE = {"name": "IncompressibleCFD", "uuid": "dd2251d0-93a7-489a-a68a-c691db4cf20f",
           "url": "https://github.com/Yuvraj2710/IncompressibleCFD", "rev": "master"}
#: GitHub's API for the newest commits of the package's master branch, each with its tree.
COMMITS = (PACKAGE["url"].replace("https://github.com/", "https://api.github.com/repos/")
           + f"/commits?sha={PACKAGE['rev']}&per_page=100")
#: How to install what a run needs.
INSTALL = "pip install -r requirements-local.txt"
#: How long Python's exit waits for a run in Julia to end, in seconds, before it leaves
#: without Julia's own exit.
EXIT_WAIT = 10

#: Runs a script in a module of its own, keeping what it prints, and reads its run s and its
#: problem pb into plain values, which leave Julia as Python's; or Julia's message, should
#: the script fail. What the script prints goes to a file, by way of the process's standard
#: output, which takes what the rest of the app prints meanwhile too. What the script
#: defines is in a newer world than app_run, which reads it with invokelatest. A cavity is
#: the references' (validation.cavity_profiles) if it is the unit square with its lid at
#: unit speed.
#:
#: The fields of a run are those of its state on cells. A MAC grid's are its own: u and v
#: averaged from the faces either side of each cell, the pressure and the scalars at its
#: centre. The DGSEM's polynomials are taken at the centres of equal cells, twice as many
#: along each direction as the pressure's nodes; Π takes the pressure to the velocity's
#: nodes first, as point_value needs.
#:
#: A run's history is the residual after each of its steps from the second, as simulate's
#: own loop works it out (driver.jl): the largest change over the step of the first
#: velocity component and of each scalar, over the step's length. The script's module has a
#: simulate of its own, which records it with the package's callback, and calls the
#: script's own callback too, if it gives one. A script's last run is the one recorded, with
#: the tolerance it was given, if the script gave one and no end time.
#:
#: A run's quantities along its sides are the package's measures, on the sides each takes:
#: each scalar's wall_gradient on the sides where it is not periodic, with its mean along the
#: side as the package's examples take it, by the widths of the cells beside it on a MAC
#: grid and by the line's quadrature on a DGSEM's; and on a MAC grid the shear stress on the
#: no-slip walls, which wall_shear_stress works out for a constant viscosity or a k-ε
#: model's. Neither is the fluid's beside solid cells. The script's problem pb may have
#: methods of its own, which app_walls calls by invokelatest.
#:
#: A convergence study is a script that sets study = mms_convergence(…), whose grids and
#: errors app_study reads; a benchmark one that sets benchmark to its quantities, a named
#: tuple of numbers, which app_benchmark reads.
_RUN = """
function app_recorder(history::Ref{Any})
    function simulate(args...; callback = nothing, kwargs...)
        steps, residuals = Int[], Float64[]
        old, before = Ref{Any}(nothing), Ref(0.0)
        function recording(st, t, it)
            now = (first(IncompressibleCFD.velocity(st)),
                   values(IncompressibleCFD.scalar_fields(st))...)
            if old[] === nothing
                old[] = map(copy, now)
            else
                push!(steps, it)
                push!(residuals, maximum(maximum(abs(a - b) for (a, b) in zip(f, o))
                                         for (f, o) in zip(now, old[])) / (t - before[]))
                foreach(copyto!, old[], now)
            end
            before[] = t
            callback === nothing || callback(st, t, it)
        end
        s = IncompressibleCFD.simulate(args...; callback = recording, kwargs...)
        tol = get(kwargs, :tend, nothing) === nothing ? get(kwargs, :tol, nothing) : nothing
        history[] = (; steps, residuals, tol)
        return s
    end
end

function app_fields(st::IncompressibleCFD.Fields)
    g = st.grid
    I, J = 1:g.Nx, 1:g.Ny
    edges = cell_faces(g)
    return (; x = edges.x, y = edges.y,
            u = [(st.U[i, j+1] + st.U[i+1, j+1]) / 2 for i in I, j in J],
            v = [(st.V[i+1, j] + st.V[i+1, j+1]) / 2 for i in I, j in J],
            p = copy(st.P),
            solid = [IncompressibleCFD.is_solid(g.solids, i + 1, j + 1) for i in I, j in J],
            sampled = false, names = [String(name) for name in keys(st.C)],
            scalars = [C[I .+ 1, J .+ 1] for C in st.C])
end

function app_fields(st::IncompressibleCFD.DGState)
    m = st.mesh
    x, y = (collect(range(0, l.L, 2 * l.Np + 1)) for l in (m.x, m.y))
    centres(edges) = (edges[1:end-1] .+ edges[2:end]) ./ 2
    at(A) = [IncompressibleCFD.point_value(st, A, a, b) for a in centres(x), b in centres(y)]
    return (; x, y, u = at(st.U), v = at(st.V), p = at(m.x.Π * st.P * m.y.Π'),
            solid = fill(false, length(x) - 1, length(y) - 1), sampled = true,
            names = [String(name) for name in keys(st.C)], scalars = [at(C) for C in st.C])
end

app_fields(st) = nothing

const APP_SIDES = (:south, :east, :north, :west)

app_along_x(side) = side === :south || side === :north

# Whether each cell beside a side of a MAC grid, in order along it, is solid.
function app_solid_beside(g, side::Symbol)
    solid(i, j) = IncompressibleCFD.is_solid(g.solids, i + 1, j + 1)
    side === :south && return [solid(i, 1) for i in 1:g.Nx]
    side === :north && return [solid(i, g.Ny) for i in 1:g.Nx]
    side === :west && return [solid(1, j) for j in 1:g.Ny]
    return [solid(g.Nx, j) for j in 1:g.Ny]
end

# The sides where a scalar is not periodic, and those where the flow meets a no-slip wall.
app_scalar_sides(pb, name) = [side for side in APP_SIDES
                              if !(IncompressibleCFD.scalars(pb)[name].bcs[side] isa Periodic)]
app_wall_sides(pb) =
    [side for side in APP_SIDES if IncompressibleCFD.boundary_conditions(pb)[side] isa NoSlip]

function app_walls(st::IncompressibleCFD.Fields, pb)
    g = st.grid
    edges = cell_faces(g)
    along(side) = app_along_x(side) ? edges.x : edges.y
    gradients = []
    for name in keys(st.C), side in app_scalar_sides(pb, name)
        e, fluid = along(side), .!app_solid_beside(g, side)
        any(fluid) || continue
        q, widths = wall_gradient(st, name, side), diff(e)
        push!(gradients, (; name = String(name), side = String(side),
                          s = (e[1:end-1] .+ e[2:end]) ./ 2, values = ifelse.(fluid, q, NaN),
                          mean = sum((q .* widths)[fluid]) / sum(widths[fluid])))
    end
    walls, model = app_wall_sides(pb), IncompressibleCFD.viscosity_model(pb)
    isempty(walls) || model === nothing || model isa IncompressibleCFD.TurbulenceModel ||
        return (; gradients, stress = nothing, why = "viscosity")
    # wall_shear_stress reads the k of a k-ε model's fields, which only its wall functions
    # use: a state without them gets zeros for them, and keeps all else it holds
    zero = zeros(g.Nx + 2, g.Ny + 2)
    kept(name) = name === :T ? (k = zero, ε = zero) : getfield(st, name)
    walled = st.T === nothing ? IncompressibleCFD.Fields(map(kept, fieldnames(typeof(st)))...) : st
    stress = map(walls) do side
        solid, τ = app_solid_beside(g, side), wall_shear_stress(walled, pb, side)
        (; side = String(side), s = along(side)[2:end-1],
           values = ifelse.(solid[1:end-1] .| solid[2:end], NaN, τ))
    end
    return (; gradients, stress, why = nothing)
end

function app_walls(st::IncompressibleCFD.DGState, pb)
    m = st.mesh
    gradients = []
    for name in keys(st.C), side in app_scalar_sides(pb, name)
        l, q = app_along_x(side) ? m.x : m.y, wall_gradient(st, name, side)
        push!(gradients, (; name = String(name), side = String(side), s = collect(l.x),
                          values = q, mean = sum(l.ω .* q) / l.L))
    end
    walled = !isempty(app_wall_sides(pb))
    return (; gradients, stress = walled ? nothing : [], why = walled ? "dgsem" : nothing)
end

app_walls(st, pb) = nothing

function app_include(code::String, history::Ref{Any})
    m = Module(:Script)
    # What a module of Julia's own has, as Main does: eval, and include, which a benchmark
    # takes its example's helpers with
    Core.eval(m, :(eval(x) = Core.eval($m, x)))
    Core.eval(m, :(include(path::AbstractString) = Base.include($m, path)))
    Core.eval(m, :(const simulate = $(app_recorder(history))))
    failure = nothing
    seconds, printed = mktemp() do path, io
        seconds = @elapsed try
            redirect_stdout(() -> include_string(m, code, "setup.jl"), io)
        catch error
            failure = sprint(showerror, error)
        finally
            close(io)
        end
        seconds, read(path, String)
    end
    return m, failure, seconds, printed
end

function app_run(code::String)
    history = Ref{Any}(nothing)
    m, failure, seconds, printed = app_include(code, history)
    failure === nothing || return (; failure, printed)
    s, pb = Base.invokelatest(m -> (isdefined(m, :s) ? m.s : nothing,
                                    isdefined(m, :pb) ? m.pb : nothing), m)
    s === nothing && return (; failure = "The script sets no run s = simulate(…).", printed)
    cavity = pb isa IncompressibleCFD.LidDrivenCavity && pb.ulid == 1 && pb.Lx == 1 &&
             pb.Ly == 1 ? pb.Re : nothing
    try
        return (; failure, steps = s.iters, t = s.t, residual = s.residual,
                divergence = s.divmax, seconds, printed, cavity, yu = collect(Float64, s.yu),
                u_cl = collect(Float64, s.u_cl), xv = collect(Float64, s.xv),
                v_cl = collect(Float64, s.v_cl), fields = app_fields(s.state),
                history = history[],
                walls = pb isa IncompressibleCFD.Problem ?
                        Base.invokelatest(app_walls, s.state, pb) : nothing)
    catch error
        return (; failure = "The script's s is no run of simulate: " * sprint(showerror, error),
                printed)
    end
end

function app_study(code::String)
    m, failure, seconds, printed = app_include(code, Ref{Any}(nothing))
    failure === nothing || return (; failure, printed)
    study = Base.invokelatest(m -> isdefined(m, :study) ? m.study : nothing, m)
    study === nothing &&
        return (; failure = "The script sets no study = mms_convergence(…).", printed)
    try
        return (; failure, seconds, printed, ns = collect(Int, study.ns),
                velocity = collect(Float64, study.eu), pressure = collect(Float64, study.ep))
    catch error
        return (; failure = "The script's study is no study of mms_convergence: " *
                            sprint(showerror, error), printed)
    end
end

function app_benchmark(code::String)
    m, failure, seconds, printed = app_include(code, Ref{Any}(nothing))
    failure === nothing || return (; failure, printed)
    found = Base.invokelatest(m -> isdefined(m, :benchmark) ? m.benchmark : nothing, m)
    found === nothing && return (; failure = "The script sets no benchmark = (…).", printed)
    try
        return (; failure, seconds, printed, names = [String(name) for name in keys(found)],
                values = [Float64(value) for value in values(found)])
    catch error
        return (; failure = "The script's benchmark is no set of named numbers: " *
                            sprint(showerror, error), printed)
    end
end
"""


@dataclass
class Fields:
    """A run's fields on cells: the edges of the cells, x along x and y along y; and at
    their centres, indexed by x then y, the velocity (u, v), the pressure p, whether a cell
    is solid and each scalar, by name. The cells are a MAC grid's own, or equal cells at
    whose centres the DGSEM's polynomials were sampled."""
    x: np.ndarray
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    p: np.ndarray
    solid: np.ndarray
    sampled: bool
    scalars: dict[str, np.ndarray]


@dataclass
class History:
    """A run's history: the residual after each of its steps from the second, as simulate
    works it out, and the tolerance a run to a steady state was given, if the script gave
    one."""
    steps: np.ndarray
    residuals: np.ndarray
    tol: float | None


@dataclass
class Side:
    """A quantity along a side of the rectangle, by the side's name: at s, the coordinate
    along it, x on the south and north sides and y on the west and east, its values, NaN
    beside solid cells; and its mean along the side, beside the fluid, if it has one."""
    side: str
    s: np.ndarray
    values: np.ndarray
    mean: float | None = None


@dataclass
class Walls:
    """A run's quantities along the sides of its rectangle: each scalar's derivative along
    the outward normal of each side where it is not periodic, by the scalar's name; and the
    shear stress the fluid exerts on each no-slip wall, or None where the package works out
    none, why saying why: "dgsem" for a DGSEM's run, "viscosity" for a viscosity that varies
    other than a k-ε model's."""
    gradients: dict[str, list[Side]]
    stress: list[Side] | None
    why: str | None = None


@dataclass
class Result:
    """What a run gives back: its steps, the time it reached, the residual it stopped at and
    its largest divergence; its wall time, which on the first run includes compiling the
    package's methods; what it printed; the Reynolds number of the references' cavity, if it
    ran that; its velocity's centrelines, u at heights y along the vertical one and v at
    abscissae x along the horizontal one; its fields, unless its discretization is one
    whose state the app does not read; its history, if the script ran simulate; and its
    quantities along its walls, if the app reads its state and the script sets its problem
    pb."""
    steps: int
    t: float
    residual: float
    divergence: float
    seconds: float
    printed: str
    cavity: float | None
    y: list[float]
    u: list[float]
    x: list[float]
    v: list[float]
    fields: Fields | None = None
    history: History | None = None
    walls: Walls | None = None


@dataclass
class Study:
    """What a convergence study gives back: the cells or elements across of each of its
    grids, and the largest velocity and pressure errors on each; its wall time and what it
    printed."""
    ns: list[int]
    velocity: list[float]
    pressure: list[float]
    seconds: float
    printed: str


@dataclass
class Benchmark:
    """What a benchmark gives back: its quantities, by name; its wall time and what it
    printed."""
    quantities: dict[str, float]
    seconds: float
    printed: str


class RunError(Exception):
    """A run, a study or a benchmark that Julia stopped: Julia's message, and what the
    script printed before."""

    def __init__(self, message: str, printed: str = ""):
        super().__init__(message)
        self.printed = printed


def in_browser() -> bool:
    """Whether the app runs in the browser, on Pyodide, where Julia does not."""
    return sys.platform == "emscripten"


def available() -> bool:
    """Whether juliacall is installed, with which a run starts Julia."""
    return not in_browser() and importlib.util.find_spec("juliacall") is not None


#: The calls waiting for the thread Julia runs in, each with the future of its outcome.
_CALLS: queue.SimpleQueue = queue.SimpleQueue()
_STARTING = threading.Lock()
_THREAD: list[threading.Thread] = []


def _serve() -> None:
    while True:
        future, call = _CALLS.get()
        if not future.set_running_or_notify_cancel():
            continue
        try:
            future.set_result(call())
        except BaseException as error:
            future.set_exception(error)


def _in_julia(call, timeout: float | None = None):
    """What call() returns or raises, called in the thread Julia runs in: a daemon thread,
    which Python's exit does not wait for. A call not begun within the timeout is dropped."""
    with _STARTING:
        if not _THREAD:
            _THREAD.append(threading.Thread(target=_serve, name="julia", daemon=True))
            _THREAD[0].start()
    future = Future()
    _CALLS.put((future, call))
    try:
        return future.result(timeout)
    except TimeoutError:
        future.cancel()
        raise


def _stopped(exitcode: int) -> None:
    """What juliacall's own exit calls in place of Julia's, once Julia's has run."""


def _stop_julia() -> None:
    """Julia's exit, at Python's, in the thread Julia runs in, ahead of juliacall's exit,
    which calls it from the main thread, where it waits forever for Julia's scheduler, which
    runs in that thread. A run that goes on past EXIT_WAIT leaves Julia without its exit."""
    lib = sys.modules["juliacall"].CONFIG["lib"]

    def stop():
        hook = lib.jl_atexit_hook
        hook.argtypes, hook.restype = [ctypes.c_int], None
        hook(0)

    try:
        _in_julia(stop, timeout=EXIT_WAIT)
    except TimeoutError:
        pass
    lib.jl_atexit_hook = _stopped


def installed_tree(project: Path) -> str | None:
    """The git tree of the package juliacall's environment, the project given, holds, as
    its manifest records it; None before the first run installs it."""
    path = project / "Manifest.toml"
    if not path.exists():
        return None
    entries = tomllib.loads(path.read_text()).get("deps", {}).get(PACKAGE["name"], [])
    return next((entry.get("git-tree-sha1") for entry in entries
                 if entry.get("uuid") == PACKAGE["uuid"]), None)


def master_trees(timeout: float = 10) -> list[str] | None:
    """The git trees of the newest commits of the package's master branch, the newest
    first, as GitHub's API gives them; None where it cannot be reached."""
    request = urllib.request.Request(COMMITS, headers={"Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return [commit["commit"]["tree"]["sha"] for commit in json.load(response)]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def behind(installed: str | None, trees: list[str] | None) -> int | None:
    """How many commits the installed tree is behind the master's newest, of the trees
    given: 0 for the newest, as many as there are for one older than all; None where
    either is unknown."""
    if installed is None or not trees:
        return None
    return trees.index(installed) if installed in trees else len(trees)


def _update(juliapkg) -> None:
    """Updates the package to the master's newest commit, where juliacall's environment
    holds an older one, so that a run takes the master the app's scripts and API reference
    follow. Before the first run installs it, or where GitHub cannot be reached, it does
    nothing."""
    installed = installed_tree(Path(juliapkg.project()))
    if installed is not None and behind(installed, master_trees()):
        juliapkg.update()


@cache
def _runner():
    """Julia's app_run, app_study and app_benchmark, in Julia started with the package: in
    the thread Julia runs in, once."""
    import juliapkg
    juliapkg.add(PACKAGE["name"], PACKAGE["uuid"], url=PACKAGE["url"], rev=PACKAGE["rev"])
    _update(juliapkg)
    from juliacall import Main as jl            # installs what is missing, then starts Julia
    atexit.register(_stop_julia)                # after juliacall's, so ahead of it
    jl.seval("using IncompressibleCFD")
    jl.seval(_RUN)
    return SimpleNamespace(run=jl.app_run, study=jl.app_study, benchmark=jl.app_benchmark)


def _fields(fields) -> Fields | None:
    if fields is None:
        return None
    floats = [np.array(values, dtype=float) for values in
              (fields.x, fields.y, fields.u, fields.v, fields.p)]
    return Fields(*floats, np.array(fields.solid, dtype=bool), bool(fields.sampled),
                  {str(name): np.array(values, dtype=float)
                   for name, values in zip(fields.names, fields.scalars)})


def _history(history) -> History | None:
    if history is None:
        return None
    return History(np.array(history.steps, dtype=int), np.array(history.residuals, dtype=float),
                   None if history.tol is None else float(history.tol))


def _side(found) -> Side:
    mean = getattr(found, "mean", None)
    return Side(str(found.side), np.array(found.s, dtype=float),
                np.array(found.values, dtype=float), None if mean is None else float(mean))


def _walls(walls) -> Walls | None:
    if walls is None:
        return None
    gradients: dict[str, list[Side]] = {}
    for found in walls.gradients:
        gradients.setdefault(str(found.name), []).append(_side(found))
    return Walls(gradients, None if walls.stress is None else [_side(found) for found in walls.stress],
                 None if walls.why is None else str(walls.why))


def _read(run) -> Result | RunError:
    if run.failure is not None:
        return RunError(run.failure, run.printed)
    return Result(run.steps, run.t, run.residual, run.divergence, run.seconds, run.printed,
                  run.cavity, list(run.yu), list(run.u_cl), list(run.xv), list(run.v_cl),
                  _fields(run.fields), _history(run.history), _walls(run.walls))


def _read_study(study) -> Study | RunError:
    if study.failure is not None:
        return RunError(study.failure, study.printed)
    return Study(list(study.ns), list(study.velocity), list(study.pressure), study.seconds,
                 study.printed)


def _read_benchmark(benchmark) -> Benchmark | RunError:
    if benchmark.failure is not None:
        return RunError(benchmark.failure, benchmark.printed)
    return Benchmark({str(name): float(value)
                      for name, value in zip(benchmark.names, benchmark.values)},
                     benchmark.seconds, benchmark.printed)


def _call(entry: str, read, script: str):
    """What Julia's entry gives back for the script, read into Python's values."""
    try:
        found = read(getattr(_runner(), entry)._jl_call_nogil(script))
    except Exception as error:
        juliacall = sys.modules.get("juliacall")
        if juliacall is None or not isinstance(error, juliacall.JuliaError):
            raise
        found = RunError(str(error))    # the error is a Julia value, which stays here
    if isinstance(found, RunError):
        raise found
    return found


def run(script: str) -> Result:
    """Runs a setup's script, as the model equations page writes it or changed, in the thread
    Julia runs in, and reads its run."""
    return _in_julia(partial(_call, "run", _read, script))


def study(script: str) -> Study:
    """Runs a convergence study's script, which sets study = mms_convergence(…), in the
    thread Julia runs in, and reads its errors."""
    return _in_julia(partial(_call, "study", _read_study, script))


def benchmark(script: str) -> Benchmark:
    """Runs a benchmark's script, which sets benchmark to its quantities, in the thread
    Julia runs in, and reads them."""
    return _in_julia(partial(_call, "benchmark", _read_benchmark, script))
