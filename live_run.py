"""Running a setup's Julia script with the package, through juliacall, where the app runs
locally. Julia does not run in the browser: the site leaves this out, with the page that
runs it (run_page.py).

juliacall (requirements-local.txt) keeps a Julia environment of its own, into which the
first run adds the package at its master branch, the one the app documents; the Julia it
runs is one it finds or installs.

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
import queue
import sys
import threading
from concurrent.futures import Future
from dataclasses import dataclass
from functools import cache, partial

#: The package, as the app's Julia project takes it (julia/Project.toml).
PACKAGE = {"name": "IncompressibleCFD", "uuid": "dd2251d0-93a7-489a-a68a-c691db4cf20f",
           "url": "https://github.com/Yuvraj2710/IncompressibleCFD", "rev": "master"}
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
_RUN = """
function app_run(code::String)
    m = Module(:Script)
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
                v_cl = collect(Float64, s.v_cl))
    catch error
        return (; failure = "The script's s is no run of simulate: " * sprint(showerror, error),
                printed)
    end
end
"""


@dataclass
class Result:
    """What a run gives back: its steps, the time it reached, the residual it stopped at and
    its largest divergence; its wall time, which on the first run includes compiling the
    package's methods; what it printed; the Reynolds number of the references' cavity, if it
    ran that; and its velocity's centrelines, u at heights y along the vertical one and v at
    abscissae x along the horizontal one."""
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


class RunError(Exception):
    """A run that Julia stopped: Julia's message, and what the script printed before."""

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


@cache
def _runner():
    """Julia's app_run, in Julia started with the package: in the thread Julia runs in, once."""
    import juliapkg
    juliapkg.add(PACKAGE["name"], PACKAGE["uuid"], url=PACKAGE["url"], rev=PACKAGE["rev"])
    from juliacall import Main as jl            # installs what is missing, then starts Julia
    atexit.register(_stop_julia)                # after juliacall's, so ahead of it
    jl.seval("using IncompressibleCFD")
    jl.seval(_RUN)
    return jl.app_run


def _read(run) -> Result | RunError:
    if run.failure is not None:
        return RunError(run.failure, run.printed)
    return Result(run.steps, run.t, run.residual, run.divergence, run.seconds, run.printed,
                  run.cavity, list(run.yu), list(run.u_cl), list(run.xv), list(run.v_cl))


def _run(script: str) -> Result:
    try:
        found = _read(_runner()._jl_call_nogil(script))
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
    return _in_julia(partial(_run, script))
