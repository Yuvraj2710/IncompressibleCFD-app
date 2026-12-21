"""Run a simulation: the setup of the model equations page, run with the package through
juliacall (live_run) on a coarse grid, where the app runs locally. The site, which runs in
the browser, where Julia does not, leaves this page out.
"""

import zlib
from urllib.parse import urlencode

import streamlit as st

import julia_script as js
import live_run
import model_equations as me
import validation as va
from charts import profile

#: The cells along each direction to choose from: even, as MAC2 needs, and few, so that a
#: run takes seconds.
CELLS = (8, 16, 24, 32, 48, 64)
#: The Reynolds numbers of the cavity with references (validation.cavity_profiles).
REFERENCES = (100, 1000)


def printed(text: str) -> None:
    """What a script printed, if anything."""
    if text:
        st.markdown("**What the script printed**")
        st.code(text, language=None)


st.title("Run a simulation")
st.markdown(
    "The setup of the **Model equations** page, run with IncompressibleCFD.jl on a coarse "
    "grid, here where the app runs on your computer: Julia does not run in the browser, so "
    "the site leaves this page out. The script is the one that page downloads; change it as "
    "you like before running it.")

if not live_run.available():
    st.info("A run needs [juliacall](https://github.com/JuliaPy/PythonCall.jl), which runs "
            f"Julia from Python. Install it with `{live_run.INSTALL}`, then start the app "
            "again. The first run installs the package, and Julia if juliacall finds none, "
            "into an environment of juliacall's own.", icon=":material/info:")
    st.stop()

if "setup" not in st.session_state:
    st.session_state["setup"] = me.from_query(st.query_params.to_dict())
options = me.normalise(me.Options(**st.session_state["setup"]))
query = me.to_query(options)
st.session_state["report_setup"] = (st.context.url or "") + (f"?{urlencode(query)}" if query else "")

st.markdown(f"**The setup.** {me.summary(options)}")
st.page_link("equations_page.py", label="Change it on the Model equations page",
             icon=":material/function:")

left, right = st.columns(2)
cells = left.select_slider(
    "Cells along each direction", CELLS, value=16, key="run_cells",
    help="MAC2 and MAC4 take as many cells; the DGSEM an eighth as many elements, of degree 4.")
steady = right.radio("Run", ["To a steady state", "Up to a time"], horizontal=True,
                     key="run_until") == "To a steady state"
tend = None if steady else right.number_input("Up to the time", min_value=0.01, value=1.0,
                                              step=0.5, key="run_tend")

written = js.script(options, cells=cells, tend=tend)
# The script in a monospaced font; a new setup, number of cells or time writes it again
st.html("<style>[class*='st-key-run_script'] textarea "
        "{ font-family: 'Source Code Pro', monospace; font-size: 0.85rem; }</style>")
script = st.text_area("The script", written, height=min(640, 22 * (written.count("\n") + 2)),
                      key=f"run_script_{zlib.crc32(written.encode())}")

if st.button("Run", type="primary", icon=":material/play_arrow:"):
    with st.spinner("Running in Julia. The first run starts Julia, which takes seconds, and "
                    "the first ever installs the package too, which takes minutes."):
        try:
            st.session_state["run"] = (script, live_run.run(script))
        except Exception as error:      # Julia's, or juliacall's while it installs or starts
            st.session_state["run"] = (script, error)

if "run" in st.session_state:
    ran, run = st.session_state["run"]
    st.subheader("The last run")
    if ran != script:
        st.caption("Of a script other than the one above, which has changed since.")
    if isinstance(run, live_run.RunError):
        st.error("Julia stopped the run:", icon=":material/error:")
        st.code(str(run), language=None)
        printed(run.printed)
    elif isinstance(run, Exception):
        st.exception(run)
    else:
        for column, (label, value, help) in zip(st.columns(5), [
                ("Steps", f"{run.steps}", None),
                ("Time reached", f"{run.t:.4g}", None),
                ("Residual", f"{run.residual:.2e}", "max |Δu| / Δt over the last step"),
                ("Largest |div u|", f"{run.divergence:.1e}", None),
                ("Wall time", f"{run.seconds:.3g} s",
                 "The first run's includes compiling the package's methods.")]):
            column.metric(label, value, help=help)
        found = va.cavity_profiles(int(run.cavity)) if run.cavity in REFERENCES else None
        # The package's centrelines stop short of the walls, whose values the references'
        # cavity, of unit size and lid speed, sets: they close its profiles, as in the gallery
        u = ([0.0, *run.y, 1.0], [0.0, *run.u, 1.0]) if found else (run.y, run.u)
        v = ([0.0, *run.x, 1.0], [0.0, *run.v, 0.0]) if found else (run.x, run.v)
        left, right = st.columns(2)
        with left:
            profile("u", "y", u, (found.reference_y, found.reference_u) if found else None,
                    "This run", found.source if found else None, "the vertical centreline",
                    upright=True)
        with right:
            profile("v", "x", v, (found.reference_x, found.reference_v) if found else None,
                    "This run", found.source if found else None, "the horizontal centreline",
                    upright=False)
        if found:
            st.caption(f"The cavity of the **Lid-driven cavity** page at Re = {int(run.cavity)}, "
                       "whose reference is of the steady flow.")
        printed(run.printed)
