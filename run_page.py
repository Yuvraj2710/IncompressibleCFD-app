"""Run a simulation: the setup of the model equations page, run with the package through
juliacall (live_run) on a coarse grid, where the app runs locally. The site, which runs in
the browser, where Julia does not, leaves this page out.
"""

import zlib
from urllib.parse import urlencode

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import julia_script as js
import live_run
import model_equations as me
import validation as va
from charts import (GREY, MAP_ARROWS, MAP_BLOCKS, ORANGE, PAPER, TEAL, blocks, described,
                    field_map, on_blocks, profile)

#: The cells along each direction to choose from: even, as MAC2 needs, and few, so that a
#: run takes seconds.
CELLS = (8, 16, 24, 32, 48, 64)
#: The Reynolds numbers of the cavity with references (validation.cavity_profiles).
REFERENCES = (100, 1000)
#: The most steps a chart of a run's history draws: a longer run's are taken evenly.
HISTORY_POINTS = 2000


def history(found: live_run.History) -> None:
    """A run's residual after each step, on a logarithmic scale, and the tolerance a run to
    a steady state stops below."""
    steps, residuals, tol = found.steps, found.residuals, found.tol
    shown = slice(None) if len(steps) <= HISTORY_POINTS else np.unique(
        np.linspace(0, len(steps) - 1, HISTORY_POINTS).round().astype(int))
    frame = pd.DataFrame({"Step": steps[shown], "Residual": residuals[shown]})
    frame = frame[frame["Residual"] > 0]
    if frame.empty:
        return
    # Ticks, and grid lines, at the powers of ten alone
    span = [frame["Residual"].min(), frame["Residual"].max(), *([tol] if tol else [])]
    decades = [10.0**k for k in range(int(np.floor(np.log10(min(span)))),
                                      int(np.ceil(np.log10(max(span)))) + 1)]
    y = alt.Y("Residual:Q", title="max |Δu| / Δt", scale=alt.Scale(type="log"),
              axis=alt.Axis(values=decades, format="~g"))
    chart = alt.Chart(frame).mark_line(color=TEAL).encode(
        x=alt.X("Step:Q", title="step"), y=y,
        tooltip=[alt.Tooltip("Step:Q"), alt.Tooltip("Residual:Q", format=".3e")])
    summary = (f"The residual max |Δu| / Δt after each step, from step {steps[0]} to step "
               f"{steps[-1]}, on a logarithmic scale: from {residuals[0]:.2g} to "
               f"{residuals[-1]:.2g}")
    if len(frame) < len(steps):
        summary += f", at {len(frame)} of its {len(steps)} steps, taken evenly"
    if tol is not None:
        chart += alt.Chart(pd.DataFrame({"Residual": [tol]})).mark_rule(
            color=GREY, strokeDash=[4, 4]).encode(y=y)
        below = np.flatnonzero(residuals <= tol)
        summary += (f". It falls below the tolerance, {tol:g}, the dashed line, after step "
                    f"{steps[below[0]]}" if below.size else
                    f". It stays above the tolerance, {tol:g}, the dashed line")
    described(chart.properties(title="The residual after each step", height=240),
              f"{summary}.", frame)


def extreme_at(frame, column: str, largest: bool = True) -> str:
    """Where a map's blocks reach the largest, or least, value of a column."""
    row = frame.loc[frame[column].idxmax() if largest else frame[column].idxmin()]
    return f"({row['x']:.2f}, {row['y']:.2f})"


def maps(fields: live_run.Fields) -> None:
    """A run's fields as maps: its speed, with arrows along its velocity, its pressure and
    each scalar."""
    x, y, solid = fields.x, fields.y, fields.solid
    along_x, along_y = blocks(x, MAP_BLOCKS), blocks(y, MAP_BLOCKS)
    nx, ny = len(x) - 1, len(y) - 1
    where = (f"at the centres of {nx} × {ny} equal cells, from the DGSEM's polynomials"
             if fields.sampled else f"on the run's {nx} × {ny} cells")
    kx, ky = (int(np.diff(starts, append=n).max()) for starts, n in ((along_x, nx), (along_y, ny)))
    if kx * ky > 1:
        where += f", averaged over blocks of {kx} × {ky} of them"
    blank = " Blank where the cells are solid." if solid.any() else ""

    def frame(values):
        return on_blocks(x, y, solid, values, along_x, along_y)

    speed = frame({"speed": np.hypot(fields.u, fields.v), "u": fields.u, "v": fields.v})
    top = speed["speed"].max()
    longer = max(x[-1], y[-1])
    arrows = on_blocks(x, y, solid, {"u": fields.u, "v": fields.v},
                       blocks(x, max(1, round(MAP_ARROWS * x[-1] / longer))),
                       blocks(y, max(1, round(MAP_ARROWS * y[-1] / longer))))
    arrows = arrows[np.hypot(arrows["u"], arrows["v"]) > 1e-9 * top]
    areas = np.outer(np.diff(x), np.diff(y)) * ~solid
    pressure = frame({"p": fields.p - (fields.p * areas).sum() / areas.sum()})
    bound = np.abs(pressure["p"]).max()
    left, right = st.columns(2)
    with left:
        field_map(speed, alt.Color("speed:Q", title="|u|",
                                   scale=alt.Scale(domain=[0, top or 1], range=[PAPER, TEAL])),
                  "The speed and direction of the flow",
                  f"The speed |u| {where}: up to {top:.3g}, at {extreme_at(speed, 'speed')}. "
                  f"Arrows of equal length point along the velocity, on {len(arrows)} "
                  f"blocks.{blank}",
                  {"x": "x", "y": "y", "speed": "|u|", "u": "u", "v": "v"}, arrows)
    with right:
        field_map(pressure, alt.Color("p:Q", title="p", scale=alt.Scale(
                      domain=[-(bound or 1), 0, bound or 1], range=[TEAL, PAPER, ORANGE])),
                  "The pressure",
                  f"The pressure p less its mean, as only its differences drive the flow, "
                  f"{where}: from {pressure['p'].min():.3g}, at "
                  f"{extreme_at(pressure, 'p', largest=False)}, to {pressure['p'].max():.3g}, at "
                  f"{extreme_at(pressure, 'p')}.{blank}", {"x": "x", "y": "y", "p": "p"})
    columns = st.columns(2) if fields.scalars else []
    for column, (name, values) in zip(columns * len(fields.scalars), fields.scalars.items()):
        scalar = frame({"value": values})
        low, high = scalar["value"].min(), scalar["value"].max()
        span = (f"{low:.3g} throughout" if low == high else
                f"from {low:.3g}, at {extreme_at(scalar, 'value', largest=False)}, to {high:.3g}, "
                f"at {extreme_at(scalar, 'value')}")
        with column:
            field_map(scalar, alt.Color("value:Q", title=name, scale=alt.Scale(
                          domain=[low, high if high > low else low + 1], range=[PAPER, ORANGE])),
                      f"The scalar {name}", f"The scalar {name} {where}: {span}.{blank}",
                      {"x": "x", "y": "y", "value": name})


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
        if run.history is not None:
            history(run.history)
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
        if run.fields is not None:
            st.markdown(f"**Its fields at t = {run.t:.4g}**")
            maps(run.fields)
        printed(run.printed)
