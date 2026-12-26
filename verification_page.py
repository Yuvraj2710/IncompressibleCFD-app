"""Verification: the observed orders of each discretization in space and of each time scheme,
against the package's manufactured solutions, and against the flows whose solutions are known
in closed form.

The errors come from data/, through validation, which the tests check without Streamlit.
"""

import altair as alt
import pandas as pd
import streamlit as st

import validation as va
from charts import described, provenance
from validation import shown_error as error, shown_orders as listed

REPOSITORY = "https://github.com/Yuvraj2710/IncompressibleCFD"
VERIFICATION = f"{REPOSITORY}#verification"
EXACT = f"{REPOSITORY}/tree/master/examples/exact_solutions"
PALETTE = ["#1a9aa1", "#e07b39", "#5b6abf", "#8a9a9c", "#b5487a", "#3f8f4f", "#c49a2c"]


def loglog(frame: pd.DataFrame, x: str, y: str, curve: str, title: str, x_title: str,
           summary: str, height: int) -> None:
    """Errors against the size on logarithmic axes, a line for each curve. The height is the
    whole chart's, its legend included."""
    frame = frame[frame[y] > 0]
    chart = alt.Chart(frame).mark_line(point=True).encode(
        x=alt.X(f"{x}:Q", title=x_title, scale=alt.Scale(
            type="log", domain=[frame[x].min() / 1.2, frame[x].max() * 1.2], nice=False)),
        y=alt.Y(f"{y}:Q", title=f"largest {y} error", scale=alt.Scale(type="log"),
                axis=alt.Axis(format=".0e")),
        color=alt.Color(f"{curve}:N", title=None, sort=list(dict.fromkeys(frame[curve])),
                        scale=alt.Scale(range=PALETTE), legend=alt.Legend(orient="bottom", columns=2)),
        tooltip=[curve, x, alt.Tooltip(f"{y}:Q", format=".3e")])
    described(chart.properties(title=title, height=height), summary, frame)


st.title("Verification")
st.markdown(
    "Validation asks whether the equations describe the flow; verification asks whether the "
    "package solves its equations right. A manufactured solution is a velocity and pressure "
    "chosen in advance, with the forcing that makes them exact, so the error of a run is the "
    "discretization's alone. As the grid is refined it falls as hᵏ, and the observed order "
    "k = log(e₁/e₂)/log(n₂/n₁) between two grids of n₁ and n₂ cells across should reach the "
    "discretization's formal order. The errors are the largest over the unknowns (L∞), the "
    "pressure's with its mean removed, as the package's "
    f"[verification]({VERIFICATION}) finds them.")

st.header("In space")
st.markdown(
    "The steady manufactured flow in the unit square, with no slip on its walls and RK3CN to its "
    "steady state. The default solution, at Re = 100, is even or odd about every wall; the "
    "generic one, at Re = 10, is symmetric about none and has a pressure gradient across the "
    "walls, which a wall treatment exact only for symmetric fields would miss. MAC2 is second "
    "order, MAC4 fourth, and the DGSEM of degree p order p + 1, n being its elements across:")
space = va.read("mms_space.csv")
studies = list(dict.fromkeys((row["solution"], row["flow"]) for row in va.rows(space)))
frame = pd.DataFrame([row | {"study": f"{row['solution']}, {row['flow']}"} for row in va.rows(space)])
left, right = st.columns(2)
for column, quantity in ((left, "velocity"), (right, "pressure")):
    with column:
        loglog(frame, "n", quantity, "study", f"The largest {quantity} error",
               "n, cells or elements across",
               f"The largest {quantity} error of the steady manufactured flow against n, the cells "
               "or elements across, on logarithmic axes, one line for each discretization and "
               "solution: the steeper the line, the higher the order.", height=560)
rows = []
for solution, flow in studies:
    ns, eu = va.series(space, "n", "velocity", solution=solution, flow=flow)
    _, ep = va.series(space, "n", "pressure", solution=solution, flow=flow)
    rows.append({"Discretization": solution, "Solution": flow, "n": ", ".join(map(str, ns)),
                 "Velocity error, finest": error(eu[-1]), "Velocity orders": listed(va.observed(ns, eu)),
                 "Pressure error, finest": error(ep[-1]), "Pressure orders": listed(va.observed(ns, ep)),
                 "Formal order": va.SPACE_ORDERS[solution]})
st.dataframe(pd.DataFrame(rows), hide_index=True)
st.markdown(
    "MAC4 on 16 × 16 cells beats MAC2 on 64 × 64. Its pressure is fourth order because its "
    "divergence closure at the walls is too: a third-order one leaves an O(h³) error in the "
    "normal velocity of the wall cells, whose viscous stress shifts the pressure. Van Leer's "
    "limiter makes MAC2's errors larger, ten times as large on 16 × 16 cells, but they fall "
    "faster than second order on these grids, as the limiter acts on fewer cells the finer the "
    "grid; it has no single formal order, falling back to upwind next to the walls, for want of "
    "a value beyond them, and at the flow's extrema.")
provenance("mms_space.csv")

st.header("In time")
st.markdown(
    "The transient manufactured flow, whose forcing varies in time, to T = 0.5 in n steps "
    "from each scheme's default step down, against a run in steps 16 times smaller on the same "
    "grid, so that the error in space cancels. Euler is first order, AB2 second, RK3 third, and "
    "RK3CN, which treats the viscous term by Crank–Nicolson, second:")
time = va.read("mms_time.csv")
grids = ("MAC2 N=16", "MAC4 N=16", "DGSEM K=4 p=3")
frame = pd.DataFrame(va.rows(time))
for column, grid in zip(st.columns(3), grids):
    with column:
        loglog(frame[frame["solution"] == grid], "dt", "velocity", "scheme", grid, "dt",
               f"The largest error of u at T = 0.5 on {grid} against the step dt, on logarithmic "
               "axes, one line for each time scheme: Euler's falls with dt, AB2's with dt², "
               "RK3's with dt³ and RK3CN's between dt² and dt³ on these steps.", height=440)
FORMAL = {"Euler": "1", "AB2": "2", "RK3": "3", "RK3CN": "2"}
rows = []
for solution, scheme in dict.fromkeys((row["solution"], row["scheme"]) for row in va.rows(time)):
    ns, e = va.series(time, "n", "velocity", solution=solution, scheme=scheme)
    rows.append({"Discretization": solution, "Scheme": scheme, "Steps": ", ".join(map(str, ns)),
                 "Error, fewest steps": error(e[0]), "Error, most steps": error(e[-1]),
                 "Orders": listed(va.observed(ns, e)), "Formal order": FORMAL[scheme]})
st.dataframe(pd.DataFrame(rows), hide_index=True, height=36 * (len(rows) + 1) + 3)
st.markdown(
    "Each scheme keeps its order on every discretization. RK3CN is second order, but on the "
    "coarsest grids' steps the third-order part of its error, from RK3, still outweighs the "
    "second-order part; on a grid twice as fine, whose default steps are half as large, its "
    "second order shows.")
provenance("mms_time.csv")

st.header("Flows with exact solutions")
st.markdown(
    "Seven flows of the Navier–Stokes equations known in closed form, which between them put to "
    "work every kind of side: walls at rest, sliding or oscillating, free-slip walls, periodic "
    "sides, inflow and outflow. Each starts from its exact solution and runs to a fixed time, or "
    "to the discretization's own steady state, as the package's "
    f"[example]({EXACT}) runs them: n is the cells or elements across a side of length 1 (or "
    "π, or 2π). With an inflow the pressure's error is also taken a quarter of the shorter side "
    "away from every corner. The errors are on the finest grid, the orders between successive "
    "grids:")
exact = va.read("exact_solutions.csv")
solutions = list(dict.fromkeys(exact.column("solution")))
for tab, solution in zip(st.tabs(solutions), solutions):
    with tab:
        rows = []
        for flow in dict.fromkeys(row["flow"] for row in va.rows(exact, solution=solution)):
            ns, eu = va.series(exact, "n", "velocity", solution=solution, flow=flow)
            _, ep = va.series(exact, "n", "pressure", solution=solution, flow=flow)
            _, ea = va.series(exact, "n", "pressure_away", solution=solution, flow=flow)
            rows.append({"Flow": flow, "n": ", ".join(map(str, ns)),
                         "Velocity": error(eu[-1]), "Orders": listed(va.observed(ns, eu)),
                         "Pressure": error(ep[-1]), "Orders ": listed(va.observed(ns, ep)),
                         "Pressure, away": error(ea[-1]),
                         "Orders away": listed(va.observed(ns, ea))})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
st.markdown(
    "MAC2 converges at second order in velocity on every flow, and in pressure too but within a "
    "few cells of the corners where an inflow meets another side. There its ghost cells leave a "
    "jump of O(h²) in the velocity, which drives a pressure singularity like the lid's at the "
    "cavity's corners and makes the largest pressure error first order; away from the corners "
    "it is second order. Its TVD limiters fall back to upwind next to an inflow, which costs an "
    "order there. Some errors are exact or nearly so: Couette's, Stokes' and periodic "
    "Poiseuille's pressures stay zero, the velocity having no divergence on the grid. The DGSEM "
    "converges at order p + 1 in velocity and about p in pressure, imposes an inflow through its "
    "fluxes with no corner singularity, and reproduces both Poiseuille flows, polynomials of "
    "degree 2, to rounding.")
provenance("exact_solutions.csv")

st.header("With a turbulence model")
st.markdown(
    "The package's `manufactured_turbulence` adds exact fields for each turbulence model, with "
    "the sources that make them exact along the manufactured flow, whose force balances the "
    "model's eddy viscosity; with a buoyancy it adds a buoyant scalar too, which diffuses with "
    "$\\kappa + \\nu_t/\\sigma_t$, pushes the flow and produces or destroys the turbulence. The "
    "k-ε model's flow is the generic manufactured one, the others' and every one with a "
    "scalar the channel at Re = 100, whose walls the models that resolve the sublayer take. "
    "MAC2 from the exact state to t = 0.5 with RK3CN, on 16, 32 and 64 cells across; MAC2 is "
    "second order for every field:")
turbulence = va.read("mms_turbulence.csv")
models = list(dict.fromkeys(turbulence.column("model")))
for tab, model in zip(st.tabs([va.TURBULENCE_MODELS[m] for m in models]), models):
    with tab:
        found = va.rows(turbulence, model=model)
        frame = pd.DataFrame([{"n": row["n"], "error": row["error"],
                               "field": va.TURBULENCE_FIELDS[row["field"]]
                               + (", buoyant" if row["scalar"] == "buoyant" else "")}
                              for row in found])
        loglog(frame, "n", "error", "field", va.TURBULENCE_MODELS[model], "n, cells across",
               f"The largest error of each field with {va.TURBULENCE_MODELS[model]} against n, the "
               "cells across, on logarithmic axes, one line for each field without a scalar and "
               "with a buoyant one: lines of slope −2 are second order.", height=440)
        rows = []
        for scalar in ("none", "buoyant"):
            for field in dict.fromkeys(row["field"] for row in va.rows(turbulence, model=model,
                                                                       scalar=scalar)):
                ns, e = va.series(turbulence, "n", "error", model=model, scalar=scalar,
                                  field=field)
                rows.append({"Scalar": "buoyant" if scalar == "buoyant" else "none",
                             "Field": va.TURBULENCE_FIELDS[field], "Error, finest": error(e[-1]),
                             "Orders": listed(va.observed(ns, e))})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
last = []
for model, scalar, field in dict.fromkeys((row["model"], row["scalar"], row["field"])
                                          for row in va.rows(turbulence)):
    ns, e = va.series(turbulence, "n", "error", model=model, scalar=scalar, field=field)
    last.append((va.observed(ns, e)[-1], model, scalar, field))
low = min(last)
st.markdown(
    f"Between 32 and 64 cells every field converges at an order from {low[0]:.2f} to "
    f"{max(last)[0]:.2f}, the lowest {va.TURBULENCE_FIELDS[low[3]]}'s with "
    f"{va.TURBULENCE_MODELS[low[1]]}" + (" and a buoyant scalar" if low[2] == "buoyant" else "")
    + ". On the coarser grids some orders lie further from 2, Spalart–Allmaras's pressure's "
    "most: there its error is not yet in its asymptotic range.")
provenance("mms_turbulence.csv")
