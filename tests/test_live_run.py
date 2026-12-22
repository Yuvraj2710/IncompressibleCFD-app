"""Running a setup in Julia through juliacall, as the run page does where the app runs
locally. The first tests run Python in place of Julia, in the thread Julia runs in. The
others need juliacall (requirements-local.txt) and skip themselves without it, as in CI's
Tests job; its Julia job installs juliacall and runs them. The first of them starts Julia,
and the first ever installs the package into juliacall's environment too, which takes
minutes.
"""

import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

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
    """app_run in place of Julia's: what it answers, or raises."""
    def app_run(script):
        if error is not None:
            raise error
        return answer
    monkeypatch.setattr(live_run, "_runner", lambda: SimpleNamespace(_jl_call_nogil=app_run))


def test_a_run_reads_julia_s_answer_into_python_s_values(monkeypatch):
    answering(monkeypatch, Answer(failure=None, steps=274, t=22.25, residual=9.8e-7,
                                  divergence=8.9e-16, seconds=3.2, printed="steps: 274\n",
                                  cavity=100.0, yu=(0.25, 0.75), u_cl=(-0.2, 0.3),
                                  xv=(0.25, 0.75), v_cl=(0.1, -0.1)))
    run = live_run.run("the script")
    assert run == live_run.Result(274, 22.25, 9.8e-7, 8.9e-16, 3.2, "steps: 274\n", 100.0,
                                  [0.25, 0.75], [-0.2, 0.3], [0.25, 0.75], [0.1, -0.1])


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
    assert len(at.main.get("vega_lite_chart")) == 2
    assert any(caption.value.startswith("The cavity of the **Lid-driven cavity** page at Re = 100")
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
