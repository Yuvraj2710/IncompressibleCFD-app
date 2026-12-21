"""The backward-facing step of the validation gallery: Gartling's (1990) step at Re = 800,
its eddies' points and centres against his and three independent studies, and its
profiles against Erturk (2008), with their errors in L∞.

The results come from data/, through validation, which the tests check without
Streamlit.
"""

import math

import altair as alt
import pandas as pd
import streamlit as st

import validation as va
from charts import GREY, ORANGE, TEAL, described, profile, provenance

REPOSITORY = "https://github.com/Yuvraj2710/IncompressibleCFD"
EXAMPLE = f"{REPOSITORY}/tree/master/examples/backward_facing_step"

#: The eddies' points, which the tables and the chart name.
POINTS = {"x1": "x₁, lower reattachment", "x2": "x₂, upper separation",
          "x3": "x₃, upper reattachment"}
#: The columns of the eddies' centres.
CENTRES = {"psi_lower": "ψ lower", "x_lower": "x lower", "y_lower": "y lower",
           "omega_lower": "ω lower", "psi_upper": "ψ upper", "x_upper": "x upper",
           "y_upper": "y upper", "omega_upper": "ω upper"}
STATIONS = (3, 7, 15)


def shown(value) -> str:
    """A value to four decimals, or a dash where a reference gives none."""
    return "–" if math.isnan(value) else f"{value:.4f}"


def frame(table: va.Table, columns: dict) -> pd.DataFrame:
    """The columns of a table as text, the references' gaps shown as dashes."""
    return pd.DataFrame({"Solution": table.column("solution")}
                        | {label: [shown(value) for value in table.column(name)]
                           for name, label in columns.items()})


def streamlines() -> None:
    """The stream function behind the step, in bands between its values, with the eddies'
    centres: the lower eddy where ψ < 0, the upper where ψ > 1/2."""
    table = va.read("step_re800_streamfunction.csv")
    found = pd.DataFrame({"x": table.column("x"), "y": table.column("y"),
                          "psi": table.column("psi")})
    dx = found["x"].iloc[found["x"].ne(0).idxmax()]
    dy = sorted(set(found["y"]))[1] - sorted(set(found["y"]))[0]
    # Each value fills the cell about its vertex; ψ is 0 on the lower wall and 1/2 on the
    # upper to rounding, so the eddies' bands start just past them
    found = found.assign(x1=found["x"] - dx / 2, x2=found["x"] + dx / 2,
                         y1=found["y"] - dy / 2, y2=found["y"] + dy / 2)
    bands = [-1e-9, 0.1, 0.2, 0.3, 0.4, 0.5 + 1e-9]
    colour = alt.Color("psi:Q", title="ψ", scale=alt.Scale(
        type="threshold", domain=bands,
        range=[ORANGE, "#c9e8e9", "#a3d7da", "#7cc5ca", "#55b2b8", "#2e9fa6", "#b85a1f"]),
        legend=alt.Legend(orient="bottom", labelOverlap=False, labelExpr=(
            "datum.label == '-1e-9' ? '0' : datum.label == '0.500000001' ? '0.5' : datum.label")))
    points = va.read("step_re800_points.csv")
    finest = dict(zip(points.header, points.rows[-1]))
    centres = pd.DataFrame({"x": [finest["x_lower"], finest["x_upper"]],
                            "y": [finest["y_lower"], finest["y_upper"]],
                            "eddy": ["lower", "upper"]})
    chart = (alt.Chart(found).mark_rect(clip=True).encode(
                 x=alt.X("x1:Q", title="x", scale=alt.Scale(domain=[0, 15], nice=False)),
                 x2="x2:Q", y=alt.Y("y1:Q", title="y", scale=alt.Scale(domain=[-0.5, 0.5])),
                 y2="y2:Q", color=colour,
                 tooltip=[alt.Tooltip("x:Q", format=".3f"), alt.Tooltip("y:Q", format=".3f"),
                          alt.Tooltip("psi:Q", title="ψ", format=".4f")])
             + alt.Chart(centres).mark_point(shape="cross", size=80, color="black").encode(
                 x="x:Q", y="y:Q", tooltip=["eddy", alt.Tooltip("x:Q", format=".3f"),
                                            alt.Tooltip("y:Q", format=".3f")]))
    # The chart takes the height Streamlit gives it: one of its own left it blank
    described(chart.properties(title="The stream function behind the step"),
              f"The stream function ψ over 0 ≤ x ≤ 15, in bands of 0.1 between 0 on the lower "
              f"wall and 1/2 on the upper: the lower eddy, where ψ < 0, runs from the step to "
              f"x₁ = {finest['x1']:.2f}, and the upper, where ψ > 1/2, from x₂ = "
              f"{finest['x2']:.2f} to x₃ = {finest['x3']:.2f}. Crosses mark the eddies' centres.",
              found[["x", "y", "psi"]].rename(columns={"psi": "ψ"}))


st.title("Backward-facing step")
st.markdown(
    "Gartling's (1990) step: a channel of height $H = 1$ behind a step of height $H/2$ at "
    "$x = 0$. The flow enters through the upper half of the inlet with a parabolic profile of "
    "mean velocity 1 and leaves through an outflow, $\\partial u/\\partial n = 0$ and $p = 0$, "
    "at $x = L = 30$; the walls are at rest. At $\\mathrm{Re} = \\bar{u} H/\\nu = 800$ the "
    "steady flow has a large eddy behind the step and a smaller one on the upper wall. It is "
    f"the standard test of an outflow condition, which the package's [example]({EXAMPLE}) "
    "runs.")

streamlines()

st.header("The eddies, against Gartling (1990)")
st.markdown(
    "MAC2 with central convection on $30N \\times N$ cells, and the DGSEM on 60 × 4 elements "
    "of degree $p$, each run with RK3CN to a residual of $10^{-6}$. The lower eddy reattaches "
    "at $x_1$; the upper separates at $x_2$ and reattaches at $x_3$. The errors are the "
    "distances from Gartling's points.")
mac2, dgsem = va.read("step_re800_points.csv"), va.read("step_re800_dgsem_points.csv")
references = va.read("step_re800_references.csv")
gartling = dict(zip(references.header, references.rows[0]))
rows = []
for table in (mac2, dgsem):
    for row in table.rows:
        found = dict(zip(table.header, row))
        rows.append({"Solution": found["solution"]}
                    | {POINTS[name].split(",")[0]: found[name] for name in POINTS}
                    | {f"error in {POINTS[name].split(',')[0]}": abs(found[name] - gartling[name])
                       for name in POINTS})
points = pd.DataFrame(rows)
st.dataframe(points, hide_index=True, column_config={
    name: st.column_config.NumberColumn(name, format="%.4f") for name in points.columns[1:]})
st.markdown("Gartling's points, and those of three independent studies:")
st.dataframe(frame(references, {name: POINTS[name].split(",")[0] for name in POINTS}),
             hide_index=True)

sizes = [int(name.split("=")[1]) for name in mac2.column("solution")]
orders = {name: va.richardson(*mac2.column(name)) for name in POINTS}
st.markdown(
    "From MAC2's three grids, the points converge at orders "
    + ", ".join(f"{orders[name][0]:.1f} ({POINTS[name].split(',')[0]})" for name in POINTS)
    + "; extrapolated at second order they are "
    + ", ".join(f"{orders[name][1]:.3f}" for name in POINTS)
    + ", against Gartling's "
    + ", ".join(f"{gartling[name]:.2f}" for name in POINTS)
    + ". The package's example adds 128 cells across, some three hours' run, whose points "
    "are within 0.25% of Gartling's for x₁ and x₃ once extrapolated, and 0.5% short for x₂, "
    "which converges the most slowly. The DGSEM of degree 8 gives x₁ and x₃ to the digits "
    "Gartling gives.")

errors = pd.DataFrame([{"N": N, "point": POINTS[name].split(",")[0],
                        "error": abs(value - gartling[name])}
                       for name in POINTS for N, value in zip(sizes, mac2.column(name))])
start = errors["error"][errors["N"] == sizes[0]].min() / 2
guide = pd.DataFrame({"N": [sizes[0], sizes[-1]], "point": "second order",
                      "error": [start, start * (sizes[0] / sizes[-1]) ** 2]})
curves = ["x₁", "x₂", "x₃", "second order"]
colour = alt.Color("point:N", title=None, sort=curves, legend=alt.Legend(orient="bottom"),
                   scale=alt.Scale(domain=curves, range=[TEAL, ORANGE, "#6a5acd", GREY]))
log_x = alt.X("N:Q", title="Cells across the channel", axis=alt.Axis(values=sizes),
              scale=alt.Scale(type="log", domain=[sizes[0] / 1.25, sizes[-1] * 1.25], nice=False))
log_y = alt.Y("error:Q", title="Distance from Gartling's point", scale=alt.Scale(type="log"))
chart = (alt.Chart(errors).mark_line(point=True).encode(
             x=log_x, y=log_y, color=colour,
             tooltip=["point", "N", alt.Tooltip("error:Q", format=".3e")])
         + alt.Chart(guide).mark_line(strokeDash=[4, 4]).encode(x=log_x, y=log_y, color=colour))
described(chart.properties(title="The points' distance from Gartling's"),
          f"The distances of MAC2's x₁, x₂ and x₃ from Gartling's on {', '.join(map(str, sizes))} "
          "cells across the channel, on logarithmic axes, with a dashed guide of second order.",
          errors.rename(columns={"N": "Cells across", "point": "Point", "error": "Distance"}))

st.subheader("The eddies' centres")
st.markdown(
    "Where the stream function is extreme in each eddy, its value there and the vorticity "
    "$\\omega = \\partial v/\\partial x - \\partial u/\\partial y$. The vorticity changes "
    "steeply across each eddy, so its value depends on exactly where the centre is put: at "
    "Gartling's own centres, (3.35, −0.20) and (7.40, 0.30), the DGSEM's is his to the digits "
    "he gives.")
centres = pd.concat([frame(mac2, CENTRES), frame(dgsem, CENTRES), frame(references, CENTRES)])
st.dataframe(centres, hide_index=True)
st.dataframe(frame(dgsem, {"omega_gartling_lower": "ω at (3.35, −0.20)",
                           "omega_gartling_upper": "ω at (7.40, 0.30)"}), hide_index=True)
provenance("step_re800_points.csv")
provenance("step_re800_dgsem_points.csv")

st.header("Profiles, against Erturk (2008)")
st.markdown(
    "Gartling's profile tables are in his paywalled paper. Erturk's are free, but come from a "
    "channel with an inlet 10 long ahead of the step, so his inflow is no longer a parabola "
    "where it meets the step, and his eddies are about 3% shorter: they test the trend rather "
    "than the digits. The profiles across the channel at three stations, MAC2 on 64 cells "
    "across:")
for tab, x in zip(st.tabs([f"x = {x}" for x in STATIONS]), STATIONS):
    with tab:
        found = va.step_profiles(x)
        left, right = st.columns(2)
        with left:
            profile("u", "y", (found.y_u, found.u), (found.reference_y, found.reference_u),
                    "MAC2, 1920 × 64 cells", found.source, f"x = {x}", upright=True)
        with right:
            profile("v", "y", (found.y_v, found.v), (found.reference_y, found.reference_v),
                    "MAC2, 1920 × 64 cells", found.source, f"x = {x}", upright=True)

deviations = va.read("step_re800_profile_deviations.csv")
table = pd.DataFrame({"x": deviations.column("x"), "N": deviations.column("N"),
                      "u": deviations.column("u"), "v": deviations.column("v")})
wide = table.pivot(index="x", columns="N", values=["u", "v"])
wide.columns = [f"{velocity}, N = {N}" for velocity, N in wide.columns]
st.markdown("The largest deviation from Erturk's values at his 21 points, in L∞:")
st.dataframe(wide.reset_index().rename(columns={"x": "Station x"}), hide_index=True,
             column_config={name: st.column_config.NumberColumn(name, format="%.2e")
                            for name in wide.columns})
st.markdown(
    "At $x = 15$, past both eddies, the profiles approach Erturk's as the grid is refined. At "
    "$x = 3$ and 7 they converge to profiles that differ from his, most in $v$ at $x = 7$, "
    "where the stream behind the step finishes its turn: there the shift of his eddies "
    "accounts for the difference.")
provenance("step_re800_profile_deviations.csv")
