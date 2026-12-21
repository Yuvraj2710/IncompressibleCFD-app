"""The lid-driven cavity of the validation gallery: the package's centreline profiles
against Ghia, Ghia & Shin (1982) at Re = 100 and Botella & Peyret (1998) at Re = 1000,
with their errors in L∞.

The results come from data/, through validation, which the tests check without
Streamlit.
"""

import altair as alt
import pandas as pd
import streamlit as st

import validation as va
from charts import described

REPOSITORY = "https://github.com/Yuvraj2710/IncompressibleCFD"
APP_REPOSITORY = "https://github.com/Yuvraj2710/IncompressibleCFD-app"
EXAMPLE = f"{REPOSITORY}/tree/master/examples/lid_driven_cavity"

#: The colours of the charts, which read on the light and the dark theme alike: the
#: package's in a teal near the theme's, a reference's or a second curve's in orange, and
#: a guide in grey.
TEAL, ORANGE, GREY = "#1a9aa1", "#e07b39", "#8a9a9c"

#: The deviation from a reference at Re = 100, which no grid brings lower: the
#: accuracy of Ghia et al.'s table itself, as the package's example finds it.
GHIA_PLATEAU = (5e-3, 9e-3)


def provenance(name: str) -> None:
    script, version = va.provenance(name)
    st.caption(f"Worked out beforehand by [`{script}`]({APP_REPOSITORY}/blob/main/{script}) "
               f"with IncompressibleCFD {version}.")


def profile_chart(along: str, coordinate: list, values: list, reference: tuple, label: str,
                  source: str, re: int) -> None:
    """One centreline: the solution as a line, the reference's points on it."""
    velocity, position = ("u", "y") if along == "u" else ("v", "x")
    solution = pd.DataFrame({position: coordinate, velocity: values, "curve": label})
    cited = source[:source.index(")") + 1]           # its authors and year
    points = pd.DataFrame({position: reference[0], velocity: reference[1], "curve": cited})
    curves = [label, cited]
    colour = alt.Color("curve:N", title=None, sort=curves, legend=alt.Legend(orient="bottom"),
                       scale=alt.Scale(domain=curves, range=[TEAL, ORANGE]))
    tooltip = [alt.Tooltip(f"{position}:Q", format=".4g"), alt.Tooltip(f"{velocity}:Q", format=".4g")]
    if along == "u":     # u along the vertical centreline: y up the page
        x, y = alt.X("u:Q", title="u"), alt.Y("y:Q", title="y")
    else:
        x, y = alt.X("x:Q", title="x"), alt.Y("v:Q", title="v")
    # The line joins the points in order along the centreline
    chart = (alt.Chart(solution).mark_line().encode(x=x, y=y, color=colour,
                                                    order=f"{position}:Q")
             + alt.Chart(points).mark_point(filled=True, size=50, opacity=1).encode(
                 x=x, y=y, color=colour, tooltip=tooltip))
    where = "x = 0.5" if along == "u" else "y = 0.5"
    summary = (f"{velocity} along {where} at Re = {re}: {label}, a line through "
               f"{len(coordinate)} points, and the {len(reference[0])} points of {source}.")
    table = pd.concat([solution, points]).rename(columns={"curve": "Curve"})
    described(chart.properties(title=f"{velocity} along {where}"), summary, table)


def profiles(re: int, label: str) -> None:
    found = va.cavity_profiles(re)
    left, right = st.columns(2)
    with left:
        profile_chart("u", found.y, found.u, (found.reference_y, found.reference_u), label,
                      found.source, re)
    with right:
        profile_chart("v", found.x, found.v, (found.reference_x, found.reference_v), label,
                      found.source, re)


st.title("Lid-driven cavity")
st.markdown(
    "The unit square, its lid ($y = 1$) sliding at $u = 1$, with no slip on the other three "
    "walls, at the Reynolds number $\\mathrm{Re} = UL/\\nu$. It is the standard first test of "
    "an incompressible solver. The package's flow is scored by its velocity on the two "
    "centrelines, $u$ along $x = 0.5$ and $v$ along $y = 0.5$, against a published table at "
    "its points $y_i$ and $x_i$:")
st.latex(r"e_u = \max_i \left|u_h(0.5, y_i) - u_{\mathrm{ref}}(y_i)\right|, \qquad "
         r"e_v = \max_i \left|v_h(x_i, 0.5) - v_{\mathrm{ref}}(x_i)\right|")
st.markdown(
    "the errors in $L^\\infty$ over the table's points. MAC2's and MAC4's profiles are "
    "interpolated between the faces where they hold the velocity, linearly and cubically, and "
    f"the DGSEM's are its polynomials. The package's [example]({EXAMPLE}) runs these cases.")

st.header("Re = 100, against Ghia, Ghia & Shin (1982)")
st.markdown(
    "Each solution is run to a steady state, MAC2 with central convection. The table below "
    "gives the largest deviation of each from Ghia et al.'s table of 17 points.")
profiles(100, "MAC2, 128 × 128 cells")
table = va.read("cavity_re100_deviations.csv")
st.dataframe(pd.DataFrame({"Solution": table.column("solution"),
                           "e_u": table.column("u"), "e_v": table.column("v")}),
             hide_index=True, column_config={
                 "e_u": st.column_config.NumberColumn("e_u, u along x = 0.5", format="%.2e"),
                 "e_v": st.column_config.NumberColumn("e_v, v along y = 0.5", format="%.2e")})
st.markdown(
    f"From 32 cells a side on, the deviation no longer falls: it settles near "
    f"{GHIA_PLATEAU[0]:.0e} in $u$ and {GHIA_PLATEAU[1]:.0e} in $v$, as MAC4 and the DGSEM, "
    "which agree with each other far closer than that, find too. That is the accuracy of the "
    "table itself: Ghia et al.'s data are good for a plot, but cannot measure the error of a "
    "solution. At Re = 1000, Botella & Peyret's can.")
provenance("cavity_re100_deviations.csv")

st.header("Re = 1000, against Botella & Peyret (1998)")
st.markdown(
    "Botella & Peyret's Chebyshev solution, with the singularity at the lid's corners "
    "subtracted, is accurate to about seven digits, so its deviation is the error of the "
    "discretization. MAC2 runs with van Leer convection to a steady state.")
profiles(1000, "MAC2, 256 × 256 cells")
errors = va.read("cavity_re1000_errors.csv")
sizes, eu, ev = errors.column("N"), errors.column("u"), errors.column("v")
ou, ov = va.orders(sizes, eu), va.orders(sizes, ev)
def shown(order):
    return "–" if order is None else f"{order:.2f}"


st.dataframe(pd.DataFrame({"N": sizes, "e_u": eu, "order_u": [shown(o) for o in ou], "e_v": ev,
                           "order_v": [shown(o) for o in ov]}),
             hide_index=True, column_config={
                 "N": st.column_config.NumberColumn("Cells a side"),
                 "e_u": st.column_config.NumberColumn("e_u", format="%.2e"),
                 "order_u": st.column_config.TextColumn("Order in u"),
                 "e_v": st.column_config.NumberColumn("e_v", format="%.2e"),
                 "order_v": st.column_config.TextColumn("Order in v")})
rows = pd.DataFrame({"N": sizes * 2, "error": eu + ev,
                     "centreline": ["e_u"] * len(sizes) + ["e_v"] * len(sizes)})
# A guide of second order, below the errors so as not to hide them
start = min(eu[0], ev[0]) / 2
line = pd.DataFrame({"N": [sizes[0], sizes[-1]],
                     "error": [start, start * (sizes[0] / sizes[-1]) ** 2],
                     "centreline": "second order"})
curves = ["e_u", "e_v", "second order"]
colour = alt.Color("centreline:N", title=None, legend=alt.Legend(orient="bottom"), sort=curves,
                   scale=alt.Scale(domain=curves, range=[TEAL, ORANGE, GREY]))
log_x = alt.X("N:Q", title="Cells a side", axis=alt.Axis(values=sizes),
              scale=alt.Scale(type="log", domain=[sizes[0] / 1.25, sizes[-1] * 1.25], nice=False))
log_y = alt.Y("error:Q", title="Error in L∞", scale=alt.Scale(type="log"))
chart = (alt.Chart(rows).mark_line(point=True).encode(
             x=log_x, y=log_y, color=colour,
             tooltip=["centreline", "N", alt.Tooltip("error:Q", format=".3e")])
         + alt.Chart(line).mark_line(strokeDash=[4, 4]).encode(x=log_x, y=log_y, color=colour))
low, high = min(ou[1:] + ov[1:]), max(ou[1:] + ov[1:])
described(chart.properties(title="Error against the cells a side"),
          f"The errors e_u and e_v on {', '.join(map(str, sizes))} cells a side, on logarithmic "
          f"axes: they fall at orders between {low:.2f} and {high:.2f}, as the dashed guide of "
          "second order does.",
          rows.rename(columns={"N": "Cells a side", "error": "Error", "centreline": "Centreline"}))

st.subheader("Extrema of the centrelines")
st.markdown(
    "The smallest $u$ along $x = 0.5$ and the largest and smallest $v$ along $y = 0.5$, with "
    "where each lies, against Papadopoulos's independent benchmark, which agrees with "
    "Botella & Peyret to about $10^{-7}$.")
reference = va.read("cavity_re1000_extrema.csv")
names = ["umin", "umin_y", "vmax", "vmax_x", "vmin", "vmin_x"]
extrema = pd.DataFrame([[f"MAC2, {N} × {N}", *row[3:]] for N, row in zip(sizes, errors.rows)]
                       + [["Papadopoulos", *reference.rows[0]]], columns=["Solution", *names])
st.dataframe(extrema, hide_index=True, column_config={
    name: st.column_config.NumberColumn(label, format="%.5f") for name, label in zip(names, [
        "min u", "at y", "max v", "at x", "min v", "at x"])})
provenance("cavity_re1000_errors.csv")
