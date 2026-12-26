"""The turbulent flows of the validation gallery, opening with fully developed channel flow:
U⁺ with the k-ε model's wall functions against Lee & Moser's (2015) DNS, the log law and
Dean's (1978) correlation, and with the models that resolve the viscous sublayer against
Moser, Kim & Mansour (1999) and Lee & Moser.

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
EXAMPLE = f"{REPOSITORY}/tree/master/examples/turbulent_channel"
STEP_EXAMPLE = f"{REPOSITORY}/tree/master/examples/turbulent_backward_step"
TMR = "https://turbmodels.larc.nasa.gov/backstep_val.html"
SHEAR_EXAMPLE = f"{REPOSITORY}/tree/master/examples/free_shear_flows"
CAVITY_EXAMPLE = f"{REPOSITORY}/tree/master/examples/turbulent_tall_cavity"
ERCOFTAC = "http://cfd.mace.manchester.ac.uk/ercoftac/doku.php?id=cases:case079"
LICENCE = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
#: The tall cavity's Rayleigh numbers, as its tables name them.
CAVITY_CASES = {"lo": "Ra = 0.86 × 10⁶", "hi": "Ra = 1.43 × 10⁶"}
#: The heights whose profiles the page charts.
CAVITY_HEIGHTS = (0.1, 0.5, 0.9)
#: The models of the free shear flows, as their tables name them, and as the page does.
SHEAR_MODELS = {"k-epsilon": "k-ε", "k-omega": "k-ω", "SST": "SST",
                "Spalart-Allmaras": "Spalart–Allmaras"}
#: The free shear flows, with their measured profiles and the TM's shift of their origin.
SHEAR_FLOWS = {"mixing layer": ("liepmann_laufer_mixing_layer.csv", "u_U1", 0.007, "U/U₁"),
               "plane jet": ("bradbury_plane_jet.csv", "u_Uc", 0.0, "U/U_c")}
#: The grids of the models that resolve the sublayer, cells across the channel.
GRIDS = (64, 128, 256)


def wall_chart(curves: list[tuple[str, list, list, str]], quantity: str, title: str,
               summary: str) -> None:
    """Profiles against y⁺ on a logarithmic axis: each curve's label, its y⁺ and values, and
    its mark: a line, the points of a reference, or a dashed guide."""
    labels = [label for label, *_ in curves]
    colours = {"line": TEAL, "points": ORANGE, "guide": GREY}
    colour = alt.Color("curve:N", title=None, sort=labels, legend=alt.Legend(orient="bottom"),
                       scale=alt.Scale(domain=labels,
                                       range=[colours[mark] for *_, mark in curves]))
    frames = [pd.DataFrame({"y⁺": y, quantity: values, "curve": label})
              for label, y, values, _ in curves]
    lowest = min(min(frame["y⁺"]) for frame in frames)
    x = alt.X("y⁺:Q", title="y⁺", scale=alt.Scale(type="log", domainMin=lowest, nice=False))
    y = alt.Y(f"{quantity}:Q", title=quantity)
    tooltip = ["curve", alt.Tooltip("y⁺:Q", format=".4g"),
               alt.Tooltip(f"{quantity}:Q", format=".4g")]
    layers = []
    for frame, (*_, mark) in zip(frames, curves):
        base = alt.Chart(frame).encode(x=x, y=y, color=colour, tooltip=tooltip)
        layers.append(base.mark_point(filled=True, size=50, opacity=1) if mark == "points" else
                      base.mark_line(strokeDash=[4, 4]) if mark == "guide" else
                      base.mark_line(point=True))
    table = pd.concat(frames).rename(columns={"curve": "Curve"})
    described(alt.layer(*layers).properties(title=title), summary, table)


def shown_re(re_tau: float) -> str:
    """Re_τ as the tabs name it: the DNS's, as it is known."""
    return f"Re_τ ≈ {va.nominal(re_tau)}"


def wall_functions() -> None:
    """The k-ε model with wall functions at Re_τ ≈ 1000, 2000 and 5200."""
    runs = va.read("turbulent_channel_wall.csv")
    references = va.read("turbulent_channel_wall_references.csv")
    profiles = va.read("turbulent_channel_wall_profiles.csv")
    st.subheader("Wall functions, against Lee & Moser (2015)")
    st.markdown(
        "The k-ε model with wall functions, which put the centres of the cells next to the "
        "walls in the log layer: on $4 \\times N_y$ uniform cells they lie at "
        "$y^+_p = \\mathrm{Re}_\\tau / N_y$, here near 100, 50 and 30. MAC2 with RK3CN, run "
        "until the residuals fall below $10^{-8}$. The profiles of the runs with $y^+_p "
        "\\approx 50$, from the wall to the centreline, against the DNS and the log law "
        "$u^+ = \\ln(E y^+)/\\kappa$, $\\kappa = 0.41$, $E = 9.8$, that the wall functions "
        "take:")
    cases = references.column("Re_tau")
    for tab, re_tau in zip(st.tabs([shown_re(r) for r in cases]), cases):
        with tab:
            found = va.rows(profiles, Re_tau=re_tau)
            dns = va.read(va.CHANNEL_DNS[re_tau])
            ys = [10 ** (1 + k * (math.log10(re_tau) - 1) / 40) for k in range(41)]
            wall_chart([("k-ε, y⁺_p ≈ 50", [row["y_plus"] for row in found],
                         [row["U_plus"] for row in found], "line"),
                        (va.source(dns), dns.column("y_plus"), dns.column("U_plus"), "points"),
                        ("log law", ys, [va.log_law(y) for y in ys], "guide")],
                       "U⁺", f"U⁺ at {shown_re(re_tau)}",
                       f"U⁺ against y⁺ on a logarithmic axis at Re_τ = {re_tau}: the k-ε model's "
                       f"{len(found)} cells from the wall to the centreline, the first at "
                       f"y⁺ ≈ 50, the {len(dns.rows)} points of {va.source(dns)}, and the log law "
                       "from y⁺ = 10 to the centreline.")
    rows = []
    for row in va.rows(runs):
        dns = va.value(references, "Ub_dns", Re_tau=row["Re_tau"])
        dean = va.value(references, "Ub_dean", Re_tau=row["Re_tau"])
        rows.append({"Re_τ": f"{row['Re_tau']:.1f}", "N_y": row["Ny"],
                     "y⁺_p": f"{row['y_plus_p']:.1f}", "U_b⁺": f"{row['Ub']:.3f}",
                     "DNS": f"{dns:.3f}",
                     "against the DNS": va.percent(va.relative(row["Ub"], dns)),
                     "Dean": f"{dean:.3f}",
                     "against Dean": va.percent(va.relative(row["Ub"], dean)),
                     "profile: max |ΔU⁺|/U⁺": f"{100 * row['max_deviation']:.2f}%"})
    st.markdown(
        "In every run the shear stress on the walls balances the driving force, so the runs "
        "test the bulk velocity $U_b^+$ at a given friction velocity, which is the skin "
        "friction $C_f = 2/U_b^{+2}$. Dean's correlation, $C_f = 0.073\\,"
        "\\mathrm{Re}_m^{-1/4}$ with $\\mathrm{Re}_m = 2 U_b \\delta/\\nu$, gives "
        "$U_b^+ = (2/0.073)^{4/7} (2\\mathrm{Re}_\\tau)^{1/7}$. The last column is the "
        "largest relative deviation of $U^+$ from the DNS over the cells from the wall to the "
        "centreline.")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    found = va.rows(runs)
    ub = [row["Ub"] for row in found]
    spread = max((max(ub[k:k + 3]) - min(ub[k:k + 3])) / min(ub[k:k + 3])
                 for k in range(0, len(ub), 3))
    high = [va.relative(row["Ub"], va.value(references, "Ub_dns", Re_tau=row["Re_tau"]))
            for row in found]
    cf = [1 - 1 / (1 + h) ** 2 for h in high]
    dean = [va.relative(row["Ub"], va.value(references, "Ub_dean", Re_tau=row["Re_tau"]))
            for row in found]
    st.markdown(
        f"Moving $y^+_p$ from 100 to 30 changes $U_b^+$ by at most {100 * spread:.2f}%: the "
        "grid next to the wall barely matters, which is what wall functions are for. The log "
        "law they take lies above the DNS between $y^+ = 30$ and 100, so the profiles lie "
        f"above it too: $U_b^+$ is {100 * min(high):.1f}% to {100 * max(high):.1f}% high, "
        f"$C_f$ {100 * min(cf):.1f}% to {100 * max(cf):.1f}% low. Against Dean, $U_b^+$ goes "
        f"from {va.percent(dean[0])} to {va.percent(dean[-1])} as $\\mathrm{{Re}}_\\tau$ "
        "rises, following the correlation's own departure from the DNS.")
    provenance("turbulent_channel_wall.csv")


def resolved() -> None:
    """The models that resolve the viscous sublayer at Re_τ ≈ 180 to 590."""
    runs = va.read("turbulent_channel_low_re.csv")
    references = va.read("turbulent_channel_low_re_references.csv")
    profiles = va.read("turbulent_channel_low_re_profiles.csv")
    st.subheader("Resolving the viscous sublayer, against Moser, Kim & Mansour (1999) and "
                 "Lee & Moser (2015)")
    st.markdown(
        "The low-Reynolds-number k-ε models of Launder & Sharma and of Chien, Wilcox's k-ω, "
        "Menter's SST and Spalart–Allmaras take the flow down to the wall, where $k$ and "
        "$\\tilde\\nu$ vanish. Their cells must be fine there: $4 \\times N_y$ cells clustered "
        "at the walls, `ClusteredSpacing(2.5)`, put the first centres at "
        "$y^+_1 \\approx 0.067\\,\\mathrm{Re}_\\tau/N_y$. Each model runs at the DNS's own "
        "$\\mathrm{Re}_\\tau$ on $N_y$ = 64, 128 and 256 cells, with RK3CN and $\\Delta t = "
        "0.05$ until the residuals fall below $10^{-8}$. The profiles on 256 cells, from the "
        "wall to the centreline:")
    model = st.selectbox("Model", list(va.CHANNEL_MODELS), format_func=va.CHANNEL_MODELS.get,
                         key="channel_model")
    name = va.CHANNEL_MODELS[model]
    cases = references.column("Re_tau")
    for tab, re_tau in zip(st.tabs([shown_re(r) for r in cases]), cases):
        with tab:
            found = va.rows(profiles, Re_tau=re_tau, model=model)
            dns = va.read(va.CHANNEL_DNS[re_tau])
            ys = [row["y_plus"] for row in found]
            left, right = st.columns(2)
            with left:
                wall_chart([(f"{name}, 256 cells", ys, [row["U_plus"] for row in found], "line"),
                            (va.source(dns), dns.column("y_plus"), dns.column("U_plus"),
                             "points")],
                           "U⁺", f"U⁺ at {shown_re(re_tau)}",
                           f"U⁺ against y⁺ on a logarithmic axis at Re_τ = {re_tau}: {name} on "
                           f"{len(found)} cells from the wall to the centreline, and the "
                           f"{len(dns.rows)} points of {va.source(dns)}.")
            with right:
                if math.isnan(found[0]["k_plus"]):
                    st.info(f"{name} carries no turbulent kinetic energy, only $\\tilde\\nu$.",
                            icon=":material/info:")
                else:
                    wall_chart([(f"{name}, 256 cells", ys, [row["k_plus"] for row in found],
                                 "line"),
                                (va.source(dns), dns.column("y_plus"), dns.column("k_plus"),
                                 "points")],
                               "k⁺", f"k⁺ at {shown_re(re_tau)}",
                               f"k⁺ against y⁺ on a logarithmic axis at Re_τ = {re_tau}: {name} "
                               f"on {len(found)} cells from the wall to the centreline, and the "
                               f"{len(dns.rows)} points of {va.source(dns)}.")
    rows = []
    for re_tau in cases:
        dns_ub = va.value(references, "Ub_dns", Re_tau=re_tau)
        dns = va.read(va.CHANNEL_DNS[re_tau])
        for model, name in va.CHANNEL_MODELS.items():
            ub = {row["Ny"]: row["Ub"] for row in va.rows(runs, Re_tau=re_tau, model=model)}
            found = va.rows(profiles, Re_tau=re_tau, model=model)
            deviation = va.channel_deviation([row["y_plus"] for row in found],
                                             [row["U_plus"] for row in found],
                                             dns.column("y_plus"), dns.column("U_plus"))
            peak = max(found, key=lambda row: -math.inf if math.isnan(row["k_plus"])
                       else row["k_plus"])
            rows.append({"Re_τ": f"{re_tau:.2f}", "Model": name}
                        | {f"N_y = {n}": f"{ub[n]:.3f}" for n in GRIDS}
                        | {"DNS": f"{dns_ub:.3f}",
                           "256 against the DNS": va.percent(va.relative(ub[256], dns_ub)),
                           "profile: max |ΔU⁺|/U⁺": f"{100 * deviation:.2f}%",
                           "k⁺ peak": ("–" if math.isnan(peak["k_plus"]) else
                                       f"{peak['k_plus']:.3f} at y⁺ = {peak['y_plus']:.1f}")})
        k = dns.column("k_plus")
        top = k.index(max(k))
        rows.append({"Re_τ": f"{re_tau:.2f}", "Model": va.source(dns)}
                    | {f"N_y = {n}": "–" for n in GRIDS}
                    | {"DNS": f"{dns_ub:.3f}", "256 against the DNS": "–",
                       "profile: max |ΔU⁺|/U⁺": "–",
                       "k⁺ peak": f"{k[top]:.3f} at y⁺ = {dns.column('y_plus')[top]:.1f}"})
    st.markdown(
        "The bulk velocity on the three grids, and on 256 cells the largest relative deviation "
        "of $U^+$ from the DNS at its points, from the wall to the centreline, and the peak of "
        "$k^+$ with its height:")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    bias, order, peak = {}, {}, {}
    for model in va.CHANNEL_MODELS:
        bias[model], order[model], peak[model] = [], [], []
        for re_tau in cases:
            ub = [va.value(runs, "Ub", Re_tau=re_tau, model=model, Ny=n) for n in GRIDS]
            bias[model].append(va.relative(ub[-1], va.value(references, "Ub_dns",
                                                            Re_tau=re_tau)))
            order[model].append(va.richardson(*ub)[0])
            k = [row["k_plus"] for row in va.rows(profiles, Re_tau=re_tau, model=model)]
            if not math.isnan(k[0]):
                dns = va.read(va.CHANNEL_DNS[re_tau]).column("k_plus")
                peak[model].append(-va.relative(max(k), max(dns)))

    def span(values: list[float], scale: float = 100, digits: int = 1) -> str:
        low, high = min(values) * scale, max(values) * scale
        return f"{low:.{digits}f} to {high:.{digits}f}"

    names = va.CHANNEL_MODELS
    st.markdown(
        "All five resolve the sublayer: at the first cells $u^+ = y^+$, and the shear stress "
        "on the walls balances the driving force. On 256 cells the k-ε models over-predict the "
        "bulk velocity, and so under-predict the skin friction: "
        + ", ".join(f"{names[m]}'s by {span(bias[m])}%" for m in ("Chien", "Launder-Sharma"))
        + ". The others come closer, differing from the DNS's by "
        + ", ".join(f"{va.percent(min(bias[m]))} to {va.percent(max(bias[m]))} ({names[m]})"
                    for m in ("k-omega", "SST", "Spalart-Allmaras"))
        + ", the most at the lowest $\\mathrm{Re}_\\tau$. Every model with $k$ puts its "
        "peak below the DNS's, and further from the wall: "
        + ", ".join(f"{names[m]}'s by {span(peak[m])}%" for m in peak if peak[m])
        + ". From 64 to 128 to 256 cells the bulk velocity converges at the orders "
        + ", ".join(f"{span(order[m], 1, 2)} ({names[m]})" for m in names)
        + ": the k-ω models' at first order or below, as ω's sublayer profile "
        "$6\\nu/(\\beta y^2)$ is singular at the wall, so their bulk velocities still fall on "
        "finer cells.")
    provenance("turbulent_channel_low_re.csv")


def step_grids() -> None:
    """The step's three grids against the measured boundary layer and reattachment, and their
    profiles' largest deviations from the measured."""
    runs = va.read("turbulent_step.csv")
    references = va.read("turbulent_step_references.csv")
    measured_cf = va.read("driver_seegmiller_cf.csv").column("cf")[0]
    x_r = va.value(references, "value", quantity="x_r")
    error = va.value(references, "error", quantity="x_r")
    rows = [{"Level": str(row["level"]), "Cells": f"{row['Nx']} × {row['Ny']}",
             "y⁺ at x/H = −4": f"{row['y_plus']:.1f}", "Re_θ": f"{row['Re_theta']:.0f}",
             "C_f at x/H = −4": f"{row['cf']:.2e}", "Re_H": f"{row['Re_H']:,.0f}",
             "x_r": f"{row['x_r']:.3f}", "against the measured": va.percent(va.relative(
                 row["x_r"], x_r))}
            for row in va.rows(runs)]
    rows.append({"Level": "Driver & Seegmiller", "Cells": "", "y⁺ at x/H = −4": "",
                 "Re_θ": "≈ 5000", "C_f at x/H = −4": f"{measured_cf:.2e}", "Re_H": "36,000",
                 "x_r": f"{x_r:.2f} ± {error:.2f}", "against the measured": ""})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    stations = {f"dev_{name}": f"x/H = {x}" for name, x in
                (("m4", "−4"), ("1", "1"), ("4", "4"), ("6", "6"), ("10", "10"))}
    st.markdown("The largest deviation of $u/U_\\mathrm{ref}$ from each measured profile:")
    st.dataframe(pd.DataFrame([{"Level": row["level"]}
                               | {label: f"{row[name]:.3f}" for name, label in stations.items()}
                               for row in va.rows(runs)]), hide_index=True)
    found = va.rows(runs)
    cf = [va.relative(row["cf"], measured_cf) for row in found]
    shift = [b["x_r"] - a["x_r"] for a, b in zip(found, found[1:])]
    st.markdown(
        "The boundary layer ahead of the step is the experiment's: $\\mathrm{Re}_\\theta$ = "
        f"{min(runs.column('Re_theta')):.0f} to {max(runs.column('Re_theta')):.0f} against "
        f"about 5000, and $C_f$ {100 * min(cf):.0f}% to {100 * max(cf):.0f}% above the measured, "
        "within its uncertainty of 7%. The reattachment falls short of the measured on every "
        f"grid, by {-100 * va.relative(found[-1]['x_r'], x_r):.1f}% on the finest, as the k-ε "
        "model is known to put it; it moves with the grid, by "
        + " and ".join(f"{d:.3f}" for d in shift)
        + ", and what moves it is the height of the cells either side of the step's top, where "
        "the wall functions take the log law ahead of the step and the shear layer starts "
        "behind it.")


def step_profiles() -> None:
    """A grid's profiles of u and −u'v' at the measured stations, its skin friction and its
    peaks of −u'v', against the measured."""
    runs = va.read("turbulent_step.csv")
    profiles = va.read("turbulent_step_profiles.csv")
    measured = va.read("driver_seegmiller_profiles.csv")
    levels = runs.column("level")
    level = st.selectbox("Grid", levels, index=len(levels) - 1, key="step_level",
                         format_func=lambda n: f"Level {n}, {va.value(runs, 'Nx', level=n)} × "
                                               f"{va.value(runs, 'Ny', level=n)} cells")
    label = f"k-ε, level {level}"
    cited = va.source(measured)
    stations = sorted({row["x_H"] for row in va.rows(profiles)})
    for tab, x in zip(st.tabs([f"x/H = {x:g}" for x in stations]), stations):
        with tab:
            found = va.rows(profiles, level=level, x_H=x)
            points = va.rows(measured, x_H=x)
            ys = [row["y_H"] for row in found]
            left, right = st.columns(2)
            with left:
                profile("u/U_ref", "y/H", (ys, [row["u"] for row in found]),
                        ([row["y_H"] for row in points], [row["u_Uref"] for row in points]),
                        label, cited, f"x/H = {x:g}", upright=True)
            with right:
                profile("−u'v'/U_ref²", "y/H", (ys, [row["uv"] for row in found]),
                        ([row["y_H"] for row in points], [-row["uv_Uref2"] for row in points]),
                        label, cited, f"x/H = {x:g}", upright=True)
    friction = va.read("turbulent_step_cf.csv")
    measured_cf = va.read("driver_seegmiller_cf.csv")
    found = va.rows(friction, level=level)
    model = pd.DataFrame({"x/H": [row["x_H"] for row in found],
                          "C_f": [row["cf"] for row in found], "curve": label})
    points = pd.DataFrame({"x/H": measured_cf.column("x_H"), "C_f": measured_cf.column("cf"),
                           "low": [c - e for c, e in zip(measured_cf.column("cf"),
                                                         measured_cf.column("cf_error"))],
                           "high": [c + e for c, e in zip(measured_cf.column("cf"),
                                                          measured_cf.column("cf_error"))],
                           "curve": va.source(measured_cf).split(",")[0]})
    curves = [label, points["curve"][0]]
    colour = alt.Color("curve:N", title=None, sort=curves, legend=alt.Legend(orient="bottom"),
                       scale=alt.Scale(domain=curves, range=[TEAL, ORANGE]))
    x_axis = alt.X("x/H:Q", title="x/H", scale=alt.Scale(domain=[-10, 40], nice=False))
    tooltip = ["curve", alt.Tooltip("x/H:Q", format=".3g"), alt.Tooltip("C_f:Q", format=".3e")]
    chart = alt.layer(
        alt.Chart(pd.DataFrame({"C_f": [0]})).mark_rule(color=GREY).encode(y="C_f:Q"),
        alt.Chart(model).mark_line().encode(x=x_axis, y=alt.Y("C_f:Q", title="C_f"),
                                            color=colour, tooltip=tooltip),
        alt.Chart(points).mark_errorbar().encode(x=x_axis, y=alt.Y("low:Q", title="C_f"),
                                                 y2="high:Q", color=colour),
        alt.Chart(points).mark_point(filled=True, size=50, opacity=1).encode(
            x=x_axis, y="C_f:Q", color=colour, tooltip=tooltip))
    described(chart.properties(title="Skin friction on the lower walls"),
              f"The skin friction C_f on the floor ahead of the step and the wall behind it, from "
              f"x/H = −10 to 40: the k-ε model on level {level}, a line through {len(model)} "
              f"nodes, and the {len(points)} points of {va.source(measured_cf)}, with their "
              "uncertainty. It is negative in the recirculation and vanishes at the "
              "reattachment.",
              pd.concat([model, points[["x/H", "C_f", "curve"]]]).rename(
                  columns={"curve": "Curve"}))
    peaks = va.read("turbulent_step_peaks.csv")
    st.markdown(f"The peak of $-\\overline{{u'v'}}/U_\\mathrm{{ref}}^2$ across the shear "
                f"layer on level {level}, the model's being $\\nu_t\\,\\partial u/\\partial y$:")
    st.dataframe(pd.DataFrame([{"x/H": f"{row['x_H']:g}",
                                "k-ε (at y/H)": f"{row['uv']:.5f} ({row['y_H']:.2f})",
                                "measured (at y/H)": f"{row['measured']:.5f} "
                                                     f"({row['y_measured']:.2f})",
                                "difference": va.percent(va.relative(row["uv"],
                                                                     row["measured"]))}
                               for row in va.rows(peaks, level=level)]), hide_index=True)


def turbulent_step() -> None:
    """Driver & Seegmiller's (1985) step with the k-ε model on three grids."""
    st.header("Turbulent backward-facing step")
    st.markdown(
        "Driver & Seegmiller's (1985) step, a validation case of NASA's [Turbulence Modeling "
        f"Resource]({TMR}): a turbulent boundary layer separates at a step of height $H$, and "
        "the shear layer it becomes reattaches to the wall behind it at $x/H = 6.26 \\pm 0.10$. "
        "`TurbulentBackwardStep()` sets it up, in lengths of $H$: a channel 8 high over the "
        "step and 9 behind it, entered 100 ahead of the step at a uniform velocity, so that "
        "its boundary layers grow to the experiment's $\\mathrm{Re}_\\theta \\approx 5000$ at "
        "$x/H = -4$, where the reference velocity $U_\\mathrm{ref}$ is taken on the centreline, "
        "and $\\mathrm{Re}_H = U_\\mathrm{ref} H/\\nu$ = 36,000. The k-ε model with wall "
        "functions, on MAC2 with van Leer's limiter and RK3 to a residual of $10^{-5}$, on "
        f"three grids from the package's [example]({STEP_EXAMPLE}), each halving the cells of "
        "the one before:")
    step_grids()
    step_profiles()
    provenance("turbulent_step.csv")


def shear_rate(references: va.Table, flow: str, source: str) -> str:
    """A reference's spreading rate, or its range."""
    low = va.value(references, "low", flow=flow, source=source)
    high = va.value(references, "high", flow=flow, source=source)
    centre = (low + high) / 2
    if low == high:
        return f"{low:.6g}"
    # The mixing layer's measured rate, ±10%
    if math.isclose(high - low, 0.2 * centre):
        return f"{centre:.3g} ± 10%"
    return f"{low:.3g} to {high:.3g}"


def free_shear_flows() -> None:
    """The self-similar mixing layer and plane jet with four models."""
    rates = va.read("free_shear_flows.csv")
    references = va.read("free_shear_flows_references.csv")
    st.header("Free shear flows")
    st.markdown(
        "The plane mixing layer between a stream at $U_1$ and fluid at rest, and the plane jet "
        "into fluid at rest, far downstream, where they are self-similar: as NASA TM 110446 "
        "(Bardina, Huang & Coakley 1997) poses them, the thin-shear-layer equations in "
        "$\\eta = y/x$, which the package's [example]({SHEAR_EXAMPLE}) solves with the "
        "package's models, their constants and eddy viscosities, rather than MAC2. The "
        "spreading rates are the TM's: across the mixing layer the distance between the "
        "heights where $(U/U_1)^2$ = 0.9 and 0.1, across the jet the height where "
        "$U/U_c = 1/2$. The TM recommends the measured rates of Liepmann & Laufer (1947) and "
        "Bradbury (1965), and gives those of its own similarity solutions; its k-ω is Wilcox's "
        "of 1988, over its range of the free streams' eddy viscosity."
        .replace("{SHEAR_EXAMPLE}", SHEAR_EXAMPLE))
    nodes = sorted({row["n"] for row in va.rows(rates)})
    tm = {"k-epsilon": "TM k-epsilon", "k-omega": "TM k-omega (1988)", "SST": "TM SST",
          "Spalart-Allmaras": "TM Spalart-Allmaras"}
    rows = []
    for flow in SHEAR_FLOWS:
        for model, name in SHEAR_MODELS.items():
            found = {row["n"]: row["rate"] for row in va.rows(rates, flow=flow, model=model)}
            rows.append({"Flow": flow, "Model": name}
                        | {f"n = {n}": f"{found[n]:.6f}" for n in nodes}
                        | {"TM 110446": shear_rate(references, flow, tm[model]),
                           "Measured": shear_rate(references, flow, "measured")})
    st.markdown(f"The spreading rates on {', '.join(map(str, nodes))} nodes:")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    finest = {(row["flow"], row["model"]): row["rate"] for row in va.rows(rates, n=nodes[-1])}
    mixing = {m: -va.relative(finest["mixing layer", m],
                              va.value(references, "low", flow="mixing layer", source="measured")
                              / 0.9) for m in SHEAR_MODELS}
    low = va.value(references, "low", flow="plane jet", source="measured")
    high = va.value(references, "high", flow="plane jet", source="measured")
    jet = {m: finest["plane jet", m] for m in SHEAR_MODELS}

    def against(rate: float) -> str:
        return ("inside the measured range" if low <= rate <= high else
                f"{100 * (rate / high - 1):.1f}% above it" if rate > high else
                f"{100 * (1 - rate / low):.1f}% below it")
    st.markdown(
        "Every model spreads the mixing layer too slowly: "
        + ", ".join(f"{SHEAR_MODELS[m]} by {100 * mixing[m]:.1f}%"
                    for m in sorted(mixing, key=mixing.get))
        + ", against the measurement's 10%. Across the jet "
        + ", ".join(f"{SHEAR_MODELS[m]}'s rate lies {against(jet[m])}" for m in SHEAR_MODELS)
        + ". The k-ε model and Spalart–Allmaras reproduce the TM's own solutions; SST lies "
        "slightly below its, and the k-ω models' rates still change in the fifth digit on "
        "finer grids.")
    model = st.selectbox("Model", list(SHEAR_MODELS), format_func=SHEAR_MODELS.get,
                         key="shear_model")
    profiles = va.read("free_shear_flows_profiles.csv")
    for tab, flow in zip(st.tabs([flow.capitalize() for flow in SHEAR_FLOWS]), SHEAR_FLOWS):
        with tab:
            file, column, shift, velocity = SHEAR_FLOWS[flow]
            measured = va.read(file)
            found = va.rows(profiles, flow=flow, model=model)
            eta = [row["eta"] for row in found]
            left, right = st.columns(2)
            with left:
                profile(velocity, "η = y/x", (eta, [row["U"] for row in found]),
                        ([y + shift for y in measured.column("y_x")], measured.column(column)),
                        SHEAR_MODELS[model], va.source(measured), f"the {flow}", upright=True)
            with right:
                profile("ν_t/(U x)", "η = y/x", (eta, [row["Nt"] for row in found]), None,
                        SHEAR_MODELS[model], None, f"the {flow}", upright=True)
    st.caption("The mixing layer's profiles are centred where $U/U_1 = 1/2$, and Liepmann & "
               "Laufer's points displaced by the TM's 0.007.")
    free = va.read("free_shear_flows_freestream.csv")
    levels = sorted({row["N_inf"] for row in va.rows(free)})
    st.markdown(
        "The spreading rates on 3201 nodes with the free streams' eddy viscosity $N_\\infty = "
        "\\nu_t/(U x)$ from $10^{-10}$ to $10^{-3}$, $k$ staying at $10^{-6}$, so that "
        "$\\omega_\\infty = k_\\infty/N_\\infty$ falls as $N_\\infty$ rises:")
    st.dataframe(pd.DataFrame([
        {"Flow": flow, "Model": name}
        | {f"N∞ = {level:.0e}": ("–" if math.isnan(rate) else f"{rate:.4f}")
           for level, rate in zip(levels, [va.value(free, "rate", flow=flow, model=model,
                                                    N_inf=level) for level in levels])}
        for flow in SHEAR_FLOWS for model, name in SHEAR_MODELS.items()]), hide_index=True)
    spread = {m: max(row["rate"] for row in va.rows(free, flow="mixing layer", model=m))
              - min(row["rate"] for row in va.rows(free, flow="mixing layer", model=m))
              for m in SHEAR_MODELS}
    st.markdown(
        "The k-ε model and SST do not depend on the free streams, their mixing layers' rates "
        f"changing by {max(spread['k-epsilon'], spread['SST']):.1e} at most, as the TM found. "
        "Spalart–Allmaras does only past $N_\\infty = 10^{-5}$. Wilcox's k-ω does throughout: "
        "its rates rise as $\\omega_\\infty$ falls, by "
        f"{spread['k-omega']:.4f} across the mixing layer, and at the TM's "
        "$N_\\infty = 10^{-8}$ lie near their low ends.")
    provenance("free_shear_flows.csv")


def tall_cavity() -> None:
    """Betts & Bokhari's (2000) tall cavity with the models that resolve the sublayer."""
    runs = va.read("turbulent_tall_cavity.csv")
    heights = va.read("turbulent_tall_cavity_heights.csv")
    peaks = va.read("turbulent_tall_cavity_measured_peaks.csv")
    st.header("Turbulent tall cavity")
    st.markdown(
        "Betts & Bokhari's (2000) experiment, [case 79]({ERCOFTAC}) of the ERCOFTAC classic "
        "database: air in a cavity 2.18 m high and 76.2 mm wide, between vertical plates held "
        "19.6 K and 39.9 K apart, so that Ra = 0.86 × 10⁶ and 1.43 × 10⁶ on the width. Its "
        "roof and floor conduct partially, which `DifferentiallyHeatedCavity(ends = "
        ":conducting)` idealizes as $\\theta = 1/2 - x$, and its core is fully turbulent. In "
        "free-fall units, with the hot plate at $x = 0$: the models that resolve the viscous "
        "sublayer, with the buoyancy's production of turbulence, on MAC2 with 32 × 256 cells "
        "clustered toward all four sides, RK3CN with steps of 0.02 from rest to a residual of "
        "$10^{-5}$, as the package's [example]({CAVITY_EXAMPLE}) runs them. The measurements "
        "are licensed [CC BY-NC-SA 4.0]({LICENCE}), so the app does not reproduce them: it "
        "shows what they make of the runs, their peaks and the runs' largest deviations from "
        "them, and the database serves the profiles themselves."
        .replace("{ERCOFTAC}", ERCOFTAC).replace("{CAVITY_EXAMPLE}", CAVITY_EXAMPLE)
        .replace("{LICENCE}", LICENCE))
    left, right = st.columns(2)
    with left:
        case = st.selectbox("Rayleigh number", list(CAVITY_CASES), format_func=CAVITY_CASES.get,
                            key="cavity_case")
    with right:
        model = st.selectbox("Model", list(va.CHANNEL_MODELS), format_func=va.CHANNEL_MODELS.get,
                             key="cavity_model")
    mid = {row["model"]: row for row in va.rows(heights, case=case, y_H=0.5)}
    measured_mid = va.rows(peaks, case=case, y_H=0.5)[0]
    def largest(model: str, column: str) -> str:
        return f"{max(row[column] for row in va.rows(heights, case=case, model=model)):.3f}"

    rows = [{"Model": va.CHANNEL_MODELS[row["model"]], "Steps": str(row["steps"]),
             "Nu": f"{row['Nu']:.2f}",
             "v at y/H = 0.5": f"+{mid[row['model']]['up']:.3f}, {mid[row['model']]['down']:.3f}",
             "max |Δv|": largest(row["model"], "dv"),
             "max |Δθ|": largest(row["model"], "dtheta")}
            for row in va.rows(runs, case=case)]
    rows.append({"Model": "Betts & Bokhari", "Steps": "–", "Nu": "–",
                 "v at y/H = 0.5": f"+{measured_mid['up']:.3f}, {measured_mid['down']:.3f}",
                 "max |Δv|": "–", "max |Δθ|": "–"})
    st.markdown(
        f"At {CAVITY_CASES[case]}: each model's steps to the steady state, the hot plate's "
        "mean Nusselt number, the peaks of $v$ at mid-height, and the largest deviations of "
        "$v$ and $\\theta$ from the measured profiles at the nine measured heights:")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    name = va.CHANNEL_MODELS[model]
    profiles = va.read("turbulent_tall_cavity_profiles.csv")
    label = f"{name}, 32 × 256 cells"
    for tab, h in zip(st.tabs([f"y/H = {h}" for h in CAVITY_HEIGHTS]), CAVITY_HEIGHTS):
        with tab:
            found = va.rows(profiles, case=case, model=model, y_H=h)
            xs = [row["x"] for row in found]
            left, right = st.columns(2)
            with left:
                profile("v", "x", (xs, [row["v"] for row in found]), None, label, None,
                        f"y/H = {h}", upright=False)
            with right:
                profile("θ", "x", (xs, [row["theta"] for row in found]), None, label, None,
                        f"y/H = {h}", upright=False)
    plate = va.rows(va.read("turbulent_tall_cavity_nusselt.csv"), case=case, model=model)
    profile("Nu", "y/H", ([row["y_H"] for row in plate], [row["Nu"] for row in plate]), None,
            label, None, "the hot plate", upright=True)
    st.markdown(f"{name}'s peaks of $v$ and its $\\theta$ at mid-width at each measured height, "
                "against the measured:")
    st.dataframe(pd.DataFrame([
        {"y/H": f"{row['y_H']:.2f}", "v up": f"{row['up']:.3f}",
         "v up, measured": f"{va.value(peaks, 'up', case=case, y_H=row['y_H']):.3f}",
         "v down": f"{row['down']:.3f}",
         "v down, measured": f"{va.value(peaks, 'down', case=case, y_H=row['y_H']):.3f}",
         "θ at mid-width": f"{row['theta_mid']:.3f}",
         "θ, measured": f"{va.value(peaks, 'theta_mid', case=case, y_H=row['y_H']):.3f}"}
        for row in va.rows(heights, case=case, model=model)]), hide_index=True)
    nu = {row["model"]: row["Nu"] for row in va.rows(runs, case=case)}
    error = {m: va.relative(mid[m]["up"], measured_mid["up"]) for m in mid}
    st.markdown(
        "At mid-height the boundary layers along the plates carry the flow. Against the "
        "measured peak of $v$ there, "
        + ", ".join(f"{va.CHANNEL_MODELS[m]}'s is {va.percent(error[m])}" for m in mid)
        + ". The mean Nusselt numbers spread from "
        f"{min(nu.values()):.2f} ({va.CHANNEL_MODELS[min(nu, key=nu.get)]}) to "
        f"{max(nu.values()):.2f} ({va.CHANNEL_MODELS[max(nu, key=nu.get)]}), by "
        f"{100 * (max(nu.values()) / min(nu.values()) - 1):.0f}%: the models differ from each "
        "other far more than the grid changes them, the package's example finding a finer "
        "grid moving Launder & Sharma's by a few percent.")
    provenance("turbulent_tall_cavity.csv")


st.title("Turbulent flows")
st.markdown(
    "The Reynolds-averaged flows of the package's turbulence models, against direct numerical "
    "simulations and experiments.")

st.header("Turbulent channel")
st.markdown(
    "Fully developed flow between two parallel walls, at $y = 0$ and $y = 2$, so the half "
    "height is $\\delta = 1$: `TurbulentChannel(Re_τ = …)`, periodic along $x$. A body force "
    "$f = (1, 0)$ stands for the mean pressure gradient, so in the steady state the wall's "
    "shear stress is $u_\\tau^2 = 1$: lengths are in $\\delta$, velocities in the friction "
    "velocity $u_\\tau$, and $\\nu = 1/\\mathrm{Re}_\\tau$. The flow is uniform along $x$, so "
    f"4 cells along it are enough. The package's [example]({EXAMPLE}) runs it.")
wall_functions()
resolved()
turbulent_step()
free_shear_flows()
tall_cavity()
