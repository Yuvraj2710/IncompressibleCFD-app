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
from charts import GREY, ORANGE, TEAL, described, provenance

REPOSITORY = "https://github.com/Yuvraj2710/IncompressibleCFD"
EXAMPLE = f"{REPOSITORY}/tree/master/examples/turbulent_channel"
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
