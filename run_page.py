"""Run a simulation: the setup of the model equations page, run with the package through
juliacall (live_run) on a coarse grid, where the app runs locally, a convergence study of
the verification page, and the gallery's benchmarks. The site, which runs in the browser,
where Julia does not, leaves this page out.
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
#: The time schemes a convergence study can take, by julia_script's names for them.
SCHEMES = {"rk3cn": "RK3CN", "rk3": "RK3", "ab2": "AB2", "euler": "Euler"}
#: Opposite sides, which share the chart of a quantity along them, the first in teal and
#: the second in orange: those along x, then those along y.
PAIRS = (("south", "north"), ("west", "east"))
#: The gallery's benchmarks, by julia_script's names for them: what the page calls each,
#: and the cells across the cavity or the step's channel to choose from, coarser than the
#: gallery's or as coarse as its coarsest.
BENCHMARKS = {"heated_cavity": ("The differentially heated cavity", (16, 32)),
              "step": ("The backward-facing step at Re = 800", (8, 16))}
#: The heated cavity's Rayleigh numbers, the gallery's.
RAYLEIGH = (1e3, 1e4, 1e5, 1e6)
#: What the first run in Julia of each start of the app takes besides, as live_run starts it.
FIRST_RUN = ("The first run starts Julia, which takes seconds; the first ever installs the "
             "package too, and the first after its master has moved on updates it, which "
             "take minutes.")
#: Why a run has no shear stress on its walls, by live_run.Walls.why.
UNSTRESSED = {
    "dgsem": "The package's wall_shear_stress takes a MAC grid's run, so a DGSEM's run has "
             "no shear stress on its walls here.",
    "viscosity": "The package's wall_shear_stress takes a constant viscosity, or a k-ε "
                 "model's, so a fluid whose viscosity varies otherwise has no shear stress "
                 "on its walls here.",
}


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


def span(values: np.ndarray) -> str:
    """The range of values, those beside solid cells left out."""
    low, high = np.nanmin(values), np.nanmax(values)
    return f"{low:.3g} throughout" if low == high else f"from {low:.3g} to {high:.3g}"


def averaged(side: live_run.Side) -> str:
    """The range of a side's values, with their mean along it unless they are the same
    all along."""
    found = span(side.values)
    return found if found.endswith("throughout") else f"{found}, {side.mean:.3g} on average"


def along_sides(sides: list[live_run.Side], label: str, title: str, summary: str) -> None:
    """A quantity along opposite sides, as they lie: against x beneath and above the
    rectangle, and up the page along y beside it. A line along each side, the second
    dashed, so that the first shows through it where they meet; broken where solid cells
    are beside it."""
    names = [side.side for side in sides]
    position = "x" if names[0] in PAIRS[0] else "y"
    frame = pd.concat([pd.DataFrame({"Side": side.side, position: side.s, label: side.values,
                                     # Each stretch between solid cells, a line of its own
                                     "stretch": np.cumsum(np.isnan(side.values))})
                       for side in sides])
    firsts = [name in (first for first, _ in PAIRS) for name in names]
    # One legend for both, of lines drawn as the sides are; none for one side
    legend = alt.Legend(orient="bottom", symbolType="stroke") if len(names) > 1 else None
    colour = alt.Color("Side:N", title=None, sort=names, legend=legend, scale=alt.Scale(
        domain=names, range=[TEAL if first else ORANGE for first in firsts]))
    dashes = alt.StrokeDash("Side:N", title=None, sort=names, legend=legend, scale=alt.Scale(
        domain=names, range=[[1, 0] if first else [6, 4] for first in firsts]))
    along = (alt.X if position == "x" else alt.Y)(f"{position}:Q", title=position)
    value = (alt.Y if position == "x" else alt.X)(f"{label}:Q", title=label,
                                                  axis=alt.Axis(format="~g"))
    chart = alt.Chart(frame.dropna()).mark_line().encode(
        along, value, color=colour, strokeDash=dashes, detail="stretch:N",
        order=f"{position}:Q", tooltip=["Side", alt.Tooltip(f"{position}:Q", format=".4g"),
                                        alt.Tooltip(f"{label}:Q", format=".4g")])
    if frame[label].isna().any():
        summary += " Left out beside solid cells."
    described(chart.properties(title=title), summary, frame.drop(columns="stretch"))


def pairs(sides: list[live_run.Side]) -> list[list[live_run.Side]]:
    """The sides that share a chart, in PAIRS' order: each pair of which some are here."""
    return [pair for pair in ([side for name in names for side in sides if side.side == name]
                              for names in PAIRS) if pair]


def named(pair: list[live_run.Side], noun: str) -> str:
    """A pair of sides in words: "south and north sides", say, or "south side"."""
    return " and ".join(side.side for side in pair) + f" {noun}" + "s" * (len(pair) > 1)


def walls(found: live_run.Walls) -> None:
    """A run's quantities along the sides of its rectangle: each scalar's derivative along
    their outward normal, and the shear stress on its walls, opposite sides sharing a chart."""
    if not found.gradients and found.stress == []:
        return
    st.markdown("**Along its sides**")
    for name, sides in found.gradients.items():
        label = f"∂{name}/∂n"
        for column, pair in zip(st.columns(2), pairs(sides)):
            with column:
                along_sides(pair, label, f"{label} along the {named(pair, 'side')}",
                            f"{label}, the derivative of {name} along the outward normal of the "
                            f"{named(pair, 'side')}: " + "; ".join(
                                f"along the {side.side} side {averaged(side)}"
                                for side in pair) + ".")
        st.caption(f"Where {name} takes values a unit apart on two walls a unit apart, as the "
                   f"temperature does in the package's heated cavities, {label} is the local "
                   f"Nusselt number, positive where {name} comes in through the wall, and its "
                   "mean along a wall that wall's Nusselt number.")
    if found.stress is None:
        st.caption(UNSTRESSED[found.why])
        return
    for column, pair in zip(st.columns(2) if found.stress else [], pairs(found.stress)):
        with column:
            along_sides(pair, "shear stress", f"The shear stress on the {named(pair, 'wall')}",
                        f"The shear stress the fluid exerts on the {named(pair, 'wall')}, "
                        f"positive along {'x' if pair[0].side in PAIRS[0] else 'y'}, at the "
                        f"nodes between the cells beside {'them' if len(pair) > 1 else 'it'}: "
                        + "; ".join(f"on the {side.side} wall {span(side.values)}"
                                    for side in pair) + ".")


def errors(quantity: str, here: tuple[list, list], theirs: tuple[list, list]) -> None:
    """A study's largest errors of a quantity against n on logarithmic axes, and the
    verification page's."""
    curves = ["Here", "The Verification page"]
    frame = pd.concat([pd.DataFrame({"n": ns, "error": found, "Study": curve})
                       for curve, (ns, found) in zip(curves, (here, theirs))])
    frame = frame[frame["error"] > 0]
    chart = alt.Chart(frame).mark_line(point=True).encode(
        x=alt.X("n:Q", title="n, cells or elements across", scale=alt.Scale(
            type="log", domain=[frame["n"].min() / 1.2, frame["n"].max() * 1.2], nice=False)),
        y=alt.Y("error:Q", title=f"largest {quantity} error", scale=alt.Scale(type="log"),
                axis=alt.Axis(format=".0e")),
        # One legend for both, of lines drawn as the curves are
        color=alt.Color("Study:N", title=None, sort=curves, scale=alt.Scale(
            domain=curves, range=[TEAL, ORANGE]), legend=alt.Legend(orient="bottom",
                                                                    symbolType="stroke")),
        strokeDash=alt.StrokeDash("Study:N", title=None, sort=curves, scale=alt.Scale(
            domain=curves, range=[[1, 0], [4, 3]])),
        tooltip=["Study", "n", alt.Tooltip("error:Q", format=".3e")])
    described(chart.properties(title=f"The largest {quantity} error", height=320),
              f"The largest {quantity} error of the steady manufactured flow against n, the "
              f"cells or elements across, on logarithmic axes: here on n = "
              f"{', '.join(map(str, here[0]))}, from {here[1][0]:.2e} to {here[1][-1]:.2e}, and "
              f"on the Verification page on n = {', '.join(map(str, theirs[0]))}, dashed.",
              frame.rename(columns={"error": f"{quantity} error"}))


def compared(found: live_run.Study, space, solution: str, flow: str) -> None:
    """A study's errors and observed orders, beside the verification page's for the same
    discretization and manufactured solution."""
    ns, eu = va.series(space, "n", "velocity", solution=solution, flow=flow)
    _, ep = va.series(space, "n", "pressure", solution=solution, flow=flow)
    theirs = {n: (u, p) for n, u, p in zip(ns, eu, ep)}
    missing = (float("nan"), float("nan"))
    st.metric("Wall time", f"{found.seconds:.3g} s")
    st.dataframe(pd.DataFrame([
        {"n": n, "Velocity error": va.shown_error(u),
         "Velocity error, Verification page": va.shown_error(theirs.get(n, missing)[0]),
         "Pressure error": va.shown_error(p),
         "Pressure error, Verification page": va.shown_error(theirs.get(n, missing)[1])}
        for n, u, p in zip(found.ns, found.velocity, found.pressure)]), hide_index=True)
    here, there = ", ".join(map(str, found.ns)), ", ".join(map(str, ns))
    st.dataframe(pd.DataFrame([
        {"Quantity": quantity, f"Orders here, n = {here}": va.shown_orders(
            va.observed(found.ns, mine)),
         f"Orders on the Verification page, n = {there}": va.shown_orders(va.observed(ns, page)),
         "Formal order": va.SPACE_ORDERS[solution]}
        for quantity, mine, page in (("Velocity", found.velocity, eu),
                                     ("Pressure", found.pressure, ep))]), hide_index=True)
    left, right = st.columns(2)
    with left:
        errors("velocity", (found.ns, found.velocity), (ns, eu))
    with right:
        errors("pressure", (found.ns, found.pressure), (ns, ep))


def heated_cavity(found: live_run.Benchmark, cells: int, ra: float) -> None:
    """A run of the heated cavity's quantities beside the gallery's, on its grids, and the
    references': as the convection page's table shows them."""
    mac2, references = va.read("heated_cavity.csv"), va.read("heated_cavity_references.csv")
    grids = list(dict.fromkeys(row["solution"] for row in va.rows(mac2, Ra=ra)))
    sources = [name for name in reversed(va.HEATED_CAVITY_SOURCES)
               if va.rows(references, Ra=ra, source=name)]
    rows = []
    for quantity, label in va.HEATED_QUANTITIES.items():
        mine = found.quantities[quantity]
        row = {"Quantity": label, f"Here, N={cells}": va.shown_value(mine, quantity)}
        row |= {f"Gallery, {grid.removeprefix('MAC2 ')}": va.shown_value(
            va.value(mac2, Ra=ra, solution=grid, quantity=quantity), quantity) for grid in grids}
        for name in sources:
            picked = va.rows(references, Ra=ra, source=name, quantity=quantity)
            row[name] = va.shown_value(picked[0]["value"] if picked else None, quantity)
        best = va.best_reference(references, ra, quantity)
        row["Here less the best reference"] = (
            "–" if best is None or np.isnan(mine) else va.signed(mine - best[1], 4)
            if quantity.endswith(("_x", "_y")) else va.percent(va.relative(mine, best[1])))
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def step(found: live_run.Benchmark, cells: int) -> None:
    """A run of the backward-facing step's points and eddies' centres beside the gallery's,
    on its grids, and Gartling's: as the step page's tables show them."""
    mac2, references = va.read("step_re800_points.csv"), va.read("step_re800_references.csv")
    [gartling] = va.rows(references, solution="Gartling (1990)")
    rows = []
    for name, label in (va.STEP_POINTS | va.STEP_CENTRES).items():
        # A dash for a point or a centre the helpers find none of, on a grid too coarse
        mine = found.quantities[name]
        rows.append({"Quantity": label,
                     f"Here, N={cells}": "–" if np.isnan(mine) else f"{mine:.4f}"}
                    | {f"Gallery, {row['solution'].removeprefix('MAC2 ')}": f"{row[name]:.4f}"
                       for row in va.rows(mac2)}
                    | {"Gartling (1990)": f"{gartling[name]:.4f}",
                       "Here less Gartling's": "–" if np.isnan(mine) else
                       va.signed(mine - gartling[name], 4)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)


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
    "you like before running it. Below, a convergence study of the **Verification** page and "
    "two of the gallery's benchmarks run the same way.")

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
    help="MAC2 and MAC4 take as many cells; the DGSEM an eighth as many elements, of degree 4. "
         "The backward-facing step takes a quarter as many, at least 4, across its channel, and "
         "as many along each unit of its length; the turbulent channel half as many across it, "
         "and 4 along it, where the flow does not change; and the turbulent step an eighth as "
         "many, rounded down to an even number and at least 2, along each unit of its length, "
         "the step's height, across and along.")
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
    with st.spinner(f"Running in Julia. {FIRST_RUN}"):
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
        if run.walls is not None:
            walls(run.walls)
        printed(run.printed)

st.header("A convergence study")
st.markdown(
    "A study of the **Verification** page, run here on three grids coarser than its own: the "
    "steady manufactured flow, whose exact solution makes the error of a run the "
    "discretization's alone. On the grids both run, the errors should be the page's.")
space = va.read("mms_space.csv")
studies = list(dict.fromkeys((row["solution"], row["flow"]) for row in va.rows(space)))
left, right = st.columns(2)
chosen = left.selectbox("Discretization and manufactured solution", studies,
                        format_func=lambda study: f"{study[0]}, the {study[1]} solution",
                        key="study_choice")
scheme = right.radio("Time scheme", list(SCHEMES), format_func=SCHEMES.get, horizontal=True,
                     key="study_scheme", help="The Verification page's studies take RK3CN.")
study_script = js.study_script(*chosen, scheme)
st.code(study_script, language="julia")
if st.button("Run the study", icon=":material/play_arrow:", key="study_run"):
    with st.spinner(f"Running the study in Julia, a few seconds a grid. {FIRST_RUN}"):
        try:
            st.session_state["study"] = (chosen, scheme, live_run.study(study_script))
        except Exception as error:      # Julia's, or juliacall's while it installs or starts
            st.session_state["study"] = (chosen, scheme, error)

if "study" in st.session_state:
    (solution, flow), ran_scheme, found = st.session_state["study"]
    st.subheader(f"The last study: {solution}, the {flow} solution, with {SCHEMES[ran_scheme]}")
    if isinstance(found, live_run.RunError):
        st.error("Julia stopped the study:", icon=":material/error:")
        st.code(str(found), language=None)
        printed(found.printed)
    elif isinstance(found, Exception):
        st.exception(found)
    else:
        compared(found, space, solution, flow)

st.header("The gallery's benchmarks")
st.markdown(
    "Two benchmarks of the gallery, run here on grids coarser than its own, or as coarse as its "
    "coarsest, by the calls of its scripts: the package's examples run them, and their helpers "
    "work out the quantities the gallery sets against the references.")
left, middle, right = st.columns(3)
benchmark = left.selectbox("Benchmark", list(BENCHMARKS), key="benchmark_choice",
                           format_func=lambda name: BENCHMARKS[name][0])
across = middle.radio("Cells across", BENCHMARKS[benchmark][1], horizontal=True,
                      key=f"benchmark_cells_{benchmark}",
                      help="Across the cavity, or across the step's channel, 30 times as long.")
ra = right.radio("Rayleigh number", RAYLEIGH, format_func=va.power, horizontal=True,
                 key="benchmark_ra") if benchmark == "heated_cavity" else None
benchmark_script = js.benchmark_script(benchmark, across, ra)
st.code(benchmark_script, language="julia")
if st.button("Run the benchmark", icon=":material/play_arrow:", key="benchmark_run"):
    with st.spinner(f"Running the benchmark in Julia, from seconds to minutes. {FIRST_RUN}"):
        try:
            st.session_state["benchmark"] = ((benchmark, across, ra),
                                             live_run.benchmark(benchmark_script))
        except Exception as error:      # Julia's, or juliacall's while it installs or starts
            st.session_state["benchmark"] = ((benchmark, across, ra), error)

if "benchmark" in st.session_state:
    (ran, ran_across, ran_ra), found = st.session_state["benchmark"]
    name, at = BENCHMARKS[ran][0], f" at Ra = {va.power(ran_ra)}" if ran_ra else ""
    st.subheader(f"The last benchmark: {name[0].lower() + name[1:]}{at}, on {ran_across} cells "
                 "across")
    if isinstance(found, live_run.RunError):
        st.error("Julia stopped the benchmark:", icon=":material/error:")
        st.code(str(found), language=None)
        printed(found.printed)
    elif isinstance(found, Exception):
        st.exception(found)
    else:
        st.metric("Wall time", f"{found.seconds:.3g} s")
        if ran == "heated_cavity":
            heated_cavity(found, ran_across, ran_ra)
        else:
            step(found, ran_across)
        printed(found.printed)
