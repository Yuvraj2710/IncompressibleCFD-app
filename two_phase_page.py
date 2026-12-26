"""The two-phase flows of the validation gallery, opening with surface tension: a drop at rest,
its pressure jump against Laplace's law and its spurious currents, with a phase field, a volume
fraction and a conservative level set, and a capillary wave's amplitude against Prosperetti's
(1981) solution.

The results come from data/, through validation, which the tests check without Streamlit.
"""

import altair as alt
import pandas as pd
import streamlit as st

import validation as va
from charts import GREY, ORANGE, TEAL, described, provenance

REPOSITORY = "https://github.com/Yuvraj2710/IncompressibleCFD"
DROP_EXAMPLE = f"{REPOSITORY}/tree/master/examples/static_drop"
WAVE_EXAMPLE = f"{REPOSITORY}/tree/master/examples/capillary_wave"
#: How the fluids are told apart, as the drop's tables name it, and as the page does.
METHODS = {"phase field": "Phase field", "volume of fluid": "Volume of fluid",
           "level set": "Conservative level set"}
#: The drop's fluids, by the density around the drop.
FLUIDS = {1.0: "1 and 1", 0.1: "1 and 0.1"}


def lines(frame: pd.DataFrame, x: str, y: str, title: str, summary: str,
          curves: dict[str, tuple[str, list[int]]], guide: float | None = None) -> None:
    """The curves of frame's column "Curve" against x, each in its colour and its dashes, and a
    horizontal guide."""
    names = list(curves)
    scale = alt.Scale(domain=names, range=[colour for colour, _ in curves.values()])
    dashes = alt.Scale(domain=names, range=[dash for _, dash in curves.values()])
    legend = alt.Legend(orient="bottom", columns=3)
    chart = alt.Chart(frame).mark_line().encode(
        x=alt.X(f"{x}:Q", title=x), y=alt.Y(f"{y}:Q", title=y),
        color=alt.Color("Curve:N", title=None, sort=names, scale=scale, legend=legend),
        strokeDash=alt.StrokeDash("Curve:N", title=None, sort=names, scale=dashes, legend=legend),
        order=f"{x}:Q",
        tooltip=["Curve", alt.Tooltip(f"{x}:Q", format=".4g"), alt.Tooltip(f"{y}:Q", format=".4g")])
    if guide is not None:
        chart += alt.Chart(pd.DataFrame({y: [guide]})).mark_rule(
            strokeDash=[2, 3], color=GREY).encode(y=f"{y}:Q")
    described(chart.properties(title=title), summary, frame)


def static_drop() -> None:
    """The drop at rest: the pressure through it, its jump and its currents."""
    runs = va.read("static_drop.csv")
    pressure = va.read("static_drop_pressure.csv")
    st.header("Static drop")
    st.markdown(
        "A circular drop of radius 0.25 at rest in a unit box with no-slip walls, its surface "
        "tension $\\sigma = 1$ and both fluids' kinematic viscosity 0.1. Nothing should move, "
        "and the pressure inside the drop should exceed the pressure outside it by "
        "$\\sigma/R$, Laplace's law. A discretization whose surface tension no pressure "
        "gradient balances keeps the drop stirring instead: its spurious currents. MAC2 with "
        f"RK3CN on N × N cells, as the package's [static_drop]({DROP_EXAMPLE}) example runs it: "
        "the phase field, its interface $2\\varepsilon$ wide for $\\varepsilon = 2h$, to a "
        "residual of $10^{-10}$, and the volume fraction and the level set to $t = 2$. The "
        "pressure along the line through the drop's centre on 128 × 128 cells:")
    frame = pd.DataFrame({"x": pressure.column("x"), "p − p(corner)": pressure.column("p"),
                          "Curve": [METHODS[m] for m in pressure.column("method")]})
    lines(frame, "x", "p − p(corner)", "Pressure through the drop's centre",
          "The pressure along y = 0.5, less the corner's, with a phase field, a volume fraction "
          "and a conservative level set on 128 × 128 cells: near 0 outside the drop and near "
          "4 = σ/R inside it, 0.25 < x < 0.75. The dotted guide is Laplace's 4.",
          dict(zip(METHODS.values(), ((TEAL, [1, 0]), (ORANGE, [1, 0]), (GREY, [6, 3])))),
          guide=4.0)
    table = []
    for method, density in dict.fromkeys(zip(runs.column("method"), runs.column("density"))):
        found = va.rows(runs, method=method, density=density)
        errors = [va.laplace_error(row) for row in found]
        for row, error, order in zip(found, errors,
                                     [None] + va.observed([r["N"] for r in found], errors)):
            table.append({"Method": METHODS[method], "Densities": FLUIDS[density], "N": row["N"],
                          "R": f"{row['radius']:.4f}", "Δp": f"{row['jump']:.4f}",
                          "σ/R": f"{row['laplace']:.4f}", "Error": f"{100 * error:.4f}%",
                          "Order": "–" if order is None else f"{order:.2f}",
                          "max |u|, end": va.shown_error(row["velocity_end"]),
                          "max |u|, run": va.shown_error(row["velocity_run"])})
    st.dataframe(pd.DataFrame(table), hide_index=True, height="content")
    st.caption("Densities of the drop and of the fluid around it; max |u| is the largest velocity "
               "component, at the end of the run and over all of it.")

    def finest(method, density=1.0):
        return va.rows(runs, method=method, density=density, N=128)[0]
    field, fraction, level = (finest(method) for method in METHODS)
    st.markdown(
        "Every method's pressure jump converges to Laplace's at about second order or faster. "
        "On 128 × 128 cells, with fluids of the same density, it is off by "
        f"{100 * va.laplace_error(field):.3f}% with the phase field, "
        f"{100 * va.laplace_error(fraction):.3f}% with the volume fraction and "
        f"{100 * va.laplace_error(level):.4f}% with the level set, and a density ratio of 10 "
        "changes the last two little.\n\n"
        "- **The phase field** ends as a smaller drop: near a curved interface $\\phi$ shifts "
        "off ±1 on both sides, and the drop gives up the volume that takes, so its jump is "
        f"compared with $\\sigma/R$ at the radius it settles at, {field['radius']:.4f} on the "
        "finest grid. Its currents end at rounding: at rest its capillary force is a discrete "
        "gradient, which the pressure cancels.\n"
        "- **The volume fraction** keeps the drop's volume, and its currents die to rounding "
        "too, once the interface has moved to where its height functions give one curvature "
        "all round.\n"
        "- **The level set** comes nearest to Laplace's jump, but its currents do not vanish: "
        "its curvature is uniform across the interface's band only to second order. By "
        f"$t = 2$ they are down to {va.shown_error(level['velocity_end'])} on 128 × 128 cells, "
        f"and on 32 × 32, where the drop is 8 cells in radius, to "
        f"{va.shown_error(va.rows(runs, method='level set', density=1.0, N=32)[0]['velocity_end'])}.")
    provenance("static_drop.csv")


def capillary_wave() -> None:
    """The capillary wave: its amplitude against Prosperetti's, on four grids."""
    runs = va.read("capillary_wave.csv")
    history = va.read("capillary_wave_history.csv")
    exact = va.read("prosperetti1981.csv")
    st.header("Capillary wave")
    st.markdown(
        "A wave of wavelength 1 and amplitude $a_0 = 0.01$ on the interface between two fluids "
        "of density 1 and kinematic viscosity $1/\\sqrt{3000}$, without gravity, in a box 3 "
        "high, periodic along $x$. Surface tension, $\\sigma = 1$, pulls the wave flat, it "
        "overshoots, and it oscillates while the viscosity damps it. Prosperetti (1981) solved "
        "the small wave between two unbounded fluids; $\\omega_0 = \\sqrt{\\sigma k^3/2}$ is "
        "its frequency without viscosity. A phase field, its interface $2\\varepsilon$ wide "
        "for $\\varepsilon = 2h$, with the mobility $10^{-4}$, on N × 3N cells with MAC2 and "
        f"RK3CN, as the package's [capillary_wave]({WAVE_EXAMPLE}) example runs it:")
    grids = runs.column("N")
    shown = st.selectbox("Cells along the wave", grids, index=len(grids) - 1, key="wave_grid",
                         format_func=lambda n: f"{n} × {3 * n}")
    found = va.rows(history, N=shown)
    label = f"Phase field, {shown} × {3 * shown} cells"
    frame = pd.concat([
        pd.DataFrame({"ω₀t": exact.column("tau"), "a/a₀": exact.column("amplitude"),
                      "Curve": "Prosperetti (1981)"}),
        pd.DataFrame({"ω₀t": [row["tau"] for row in found],
                      "a/a₀": [row["amplitude"] for row in found], "Curve": label})])
    error = va.value(runs, "error", N=shown)
    lines(frame, "ω₀t", "a/a₀", f"Amplitude of the wave, {shown} × {3 * shown} cells",
          f"The wave's amplitude against ω₀t, from 0 to 25, some four periods: a phase field on "
          f"{shown} × {3 * shown} cells and Prosperetti's (1981) solution, which differ by at most "
          f"{error:.4f} a₀.",
          {"Prosperetti (1981)": (ORANGE, [1, 0]), label: (TEAL, [6, 3])})
    errors = runs.column("error")
    st.dataframe(pd.DataFrame([
        {"Cells": f"{row['N']} × {3 * row['N']}", "ε": f"{row['epsilon']:.5f}",
         "Steps": row["steps"], "Largest difference / a₀": f"{e:.4f}",
         "Order": "–" if order is None else f"{order:.2f}"}
        for row, e, order in zip(va.rows(runs), errors, [None] + va.observed(grids, errors))]),
        hide_index=True)
    st.markdown(
        f"The largest difference falls from {errors[0]:.3f} $a_0$ on the coarsest grid to "
        f"{errors[-1]:.4f} $a_0$ on the finest. It is mostly one of phase: on a coarse grid the "
        "wave oscillates too slowly, and falls behind. Most of it comes from the interface's "
        "width rather than from the cells, and both halve together here.")
    provenance("capillary_wave.csv")


st.title("Two-phase flows")
st.markdown(
    "Two immiscible fluids, told apart by a phase field, a volume fraction or a conservative "
    "level set, whose equations the **Model equations** page sets out. First, what surface "
    "tension does on its own: hold a drop at rest, and make a wave oscillate.")
static_drop()
st.divider()
capillary_wave()
