"""Natural and mixed convection in the validation gallery: the differentially heated cavity
against de Vahl Davis (1983), Hortmann et al. (1990) and Le Quéré (1991), Rayleigh–Bénard
convection against the linear theory and Ouertatani et al. (2008), the cavity with a hot lid
against Iwatsu et al. (1993) and later studies, and the tall cavity against Christon, Gresho
& Sutton (2002).

The results come from data/, through validation, which the tests check without
Streamlit.
"""

import math

import altair as alt
import pandas as pd
import streamlit as st

import validation as va
from charts import ORANGE, TEAL, described, provenance

REPOSITORY = "https://github.com/Yuvraj2710/IncompressibleCFD"
EXAMPLES = f"{REPOSITORY}/tree/master/examples"

#: The heated cavity's quantities, as the tables name them.
HEATED = {"psi_mid": "ψ at the centre", "psi_max": "largest |ψ|", "psi_max_x": "  at x",
          "psi_max_y": "  at y", "u_max": "largest u on x = 0.5", "u_max_y": "  at y",
          "v_max": "largest v on y = 0.5", "v_max_x": "  at x", "Nu": "Nu, hot wall",
          "Nu_max": "largest local Nu", "Nu_max_y": "  at y"}
#: The box's.
BOX = {"Nu_floor": "Nu, floor", "Nu_ceiling": "Nu, ceiling", "u_max": "largest u on x = 0.5",
       "u_max_y": "  at y", "v_max": "largest downward v on y = 0.5", "v_max_x": "  at x",
       "Nu_max": "largest local Nu, floor", "Nu_max_x": "  at x"}
#: The tall cavity's.
TALL = {"u1": "u at point 1", "theta1": "θ at point 1", "psi1": "ψ at point 1",
        "omega1": "ω at point 1", "dP14": "p at point 1 less p at point 4", "Nu": "Nu, hot wall",
        "u_hat": "kinetic energy measure û", "omega_hat": "enstrophy measure ω̂"}
RAS = (1e3, 1e4, 1e5, 1e6)


def shown(value: float, quantity: str = "") -> str:
    """A value to six significant digits, a position to four decimals, or a dash for none."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if quantity.endswith(("_x", "_y")):
        return f"{value:.4f}"
    return f"{value:.6g}"


def signed(value: float, decimals: int) -> str:
    """A difference with its sign, and none where it rounds to zero."""
    rounded = round(value, decimals)
    return f"{0:.{decimals}f}" if rounded == 0 else f"{rounded:+.{decimals}f}"


def percent(fraction) -> str:
    return "–" if fraction is None else signed(100 * fraction, 2) + "%"


def power(ra: float) -> str:
    """10³ and the like."""
    return "10" + str(round(math.log10(ra))).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))


def temperature(ra: float) -> None:
    table = va.read("heated_cavity_temperature.csv")
    found = pd.DataFrame(va.rows(table, Ra=ra))
    half = 1 / 64 * 1.05            # the cells overlap a little, to leave no seams
    found = found.assign(x1=(found["x"] - half).clip(0, 1), x2=(found["x"] + half).clip(0, 1),
                         y1=(found["y"] - half).clip(0, 1), y2=(found["y"] + half).clip(0, 1))
    colours = alt.Scale(domain=[-0.5, 0, 0.5], range=[TEAL, "#f4f1ea", ORANGE])
    chart = alt.Chart(found).mark_rect().encode(
        x=alt.X("x1:Q", title="x", scale=alt.Scale(domain=[0, 1], nice=False)), x2="x2:Q",
        y=alt.Y("y1:Q", title="y", scale=alt.Scale(domain=[0, 1], nice=False)), y2="y2:Q",
        color=alt.Color("theta:Q", title="θ", scale=colours),
        tooltip=[alt.Tooltip("x:Q", format=".3f"), alt.Tooltip("y:Q", format=".3f"),
                 alt.Tooltip("theta:Q", title="θ", format=".3f")])
    described(chart.properties(title=f"The temperature at Ra = {power(ra)}", width=320,
                               height=320),
              f"The temperature θ at Ra = {power(ra)}, from +1/2 on the hot west wall to −1/2 on "
              "the cold east wall, on the finest grid at 32 × 32 of its cells: the isotherms "
              "crowd against the heated walls as Ra grows, around a stratified core.",
              found[["x", "y", "theta"]].rename(columns={"theta": "θ"}))


def heated_cavity(ra: float) -> None:
    mac2, dgsem = va.read("heated_cavity.csv"), va.read("heated_cavity_dgsem.csv")
    references = va.read("heated_cavity_references.csv")
    grids = list(dict.fromkeys(row["solution"] for row in va.rows(mac2, Ra=ra)))
    finest_dg = list(dict.fromkeys(row["solution"] for row in va.rows(dgsem, Ra=ra)))[-1]
    sources = [name for name in reversed(va.HEATED_CAVITY_SOURCES)
               if va.rows(references, Ra=ra, source=name)]
    rows = []
    for quantity, label in HEATED.items():
        values = [va.value(mac2, Ra=ra, solution=grid, quantity=quantity) for grid in grids]
        limit, order = va.extrapolate(*values)
        dg = va.value(dgsem, Ra=ra, solution=finest_dg, quantity=quantity)
        best = va.best_reference(references, ra, quantity)
        row = {"Quantity": label} | {grid.replace("MAC2 ", ""): shown(v, quantity)
                                     for grid, v in zip(grids, values)}
        row |= {"Extrapolated": shown(limit, quantity),
                "Order": "–" if order is None else f"{order:.2f}",
                finest_dg.replace("DGSEM ", "DGSEM, "): shown(dg, quantity)}
        for name in sources:
            picked = va.rows(references, Ra=ra, source=name, quantity=quantity)
            row[name] = shown(picked[0]["value"] if picked else None, quantity)
        positional = quantity.endswith(("_x", "_y"))
        row["Extrapolated less the best reference"] = (
            "–" if best is None else
            signed(limit - best[1], 4) if positional else percent(va.relative(limit, best[1])))
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, height=fitted(rows))


def fitted(rows: list) -> int:
    """The height of a table that shows all its rows."""
    return 36 * (len(rows) + 1) + 3


st.title("Natural and mixed convection")
st.markdown(
    "Four benchmarks of a temperature that drives the flow by its buoyancy, each run by one of "
    f"the package's [examples]({EXAMPLES}), with MAC2's central convection or the DGSEM and "
    "RK3CN. Each table sets the package's values against the published ones; where a value is "
    "found on three grids, each twice as fine as the last, it is extrapolated at second order "
    "from them, with the order the three show.")

st.header("Differentially heated cavity")
st.markdown(
    "Air (Pr = 0.71) in a square cavity whose west wall is hot and east wall cold, the floor "
    "and ceiling insulated: one clockwise cell that gathers into thin layers on the heated "
    "walls as the Rayleigh number grows. Against de Vahl Davis's (1983) benchmark, Hortmann, "
    "Perić & Scheuerer's (1990) multigrid solution and Le Quéré's (1991) spectral one, in κ/L "
    "units; the last column takes the most accurate of them. MAC2's grids grow with Ra, as "
    "the layers thin; the DGSEM is of degree 8.")
for tab, ra in zip(st.tabs([f"Ra = {power(ra)}" for ra in RAS]), RAS):
    with tab:
        heated_cavity(ra)
        left, _ = st.columns([2, 3])
        with left:
            temperature(ra)
st.markdown(
    "Up to Ra = 10⁶ the Nusselt numbers and ψ converge at close to second order, and "
    "extrapolated they agree with Hortmann et al.'s and Le Quéré's to four or five digits. De "
    "Vahl Davis's values, extrapolated from coarser grids, are the least accurate at 10⁶. The "
    "package's example also runs Ra = 10⁷ and 10⁸, some two hours, where it matches Le Quéré "
    "to the digits he gives.")
provenance("heated_cavity.csv")
provenance("heated_cavity_dgsem.csv")

st.header("Rayleigh–Bénard convection")
st.markdown(
    "A fluid (Pr = 0.71) between a hot floor and a cold ceiling. In an infinite layer it stays "
    "at rest until the Rayleigh number reaches 1707.762, where rolls begin to grow "
    "(Chandrasekhar 1961). In a layer one critical wavelength long and periodic along it, the "
    "critical Rayleigh number is where the growth rate of the critical mode vanishes:")
onset = va.read("rayleigh_benard_onset.csv")
st.dataframe(pd.DataFrame({
    "Solution": onset.column("solution"),
    "Ra_c": [f"{value:.3f}" for value in onset.column("Ra_c")],
    "Error": [signed(value - va.RA_C, 3) for value in onset.column("Ra_c")]}), hide_index=True)
mac2_onset = [row["Ra_c"] for row in va.rows(onset) if row["solution"].startswith("MAC2")]
limit, order = va.extrapolate(*mac2_onset)
st.markdown(
    f"MAC2's error falls by about four with each halving of the cells (observed order "
    f"{order:.2f}), and extrapolated at second order from 16, 32 and 64 cells it is "
    f"{signed(limit - va.RA_C, 3)}; the package's example, with 128 cells as well, takes it to "
    "−0.002. The DGSEM with one element across the layer reaches the theory's value to 0.001 "
    "at degree 7.")
provenance("rayleigh_benard_onset.csv")

st.subheader("The box heated from below")
st.markdown(
    "The square box of Ouertatani et al. (2008), its sides insulated, settles into one steady "
    "roll. On the DGSEM's 8 × 8 elements of degree 4, 6 and 8, in free-fall units:")
box, ouertatani = va.read("rayleigh_benard_box.csv"), va.read("rayleigh_benard_box_references.csv")
for tab, ra in zip(st.tabs([f"Ra = {power(ra)}" for ra in (1e4, 1e5, 1e6)]), (1e4, 1e5, 1e6)):
    with tab:
        degrees = list(dict.fromkeys(row["solution"] for row in va.rows(box, Ra=ra)))
        rows = []
        for quantity, label in BOX.items():
            reference = va.value(ouertatani, Ra=ra, quantity=quantity)
            finest = va.value(box, Ra=ra, solution=degrees[-1], quantity=quantity)
            positional = quantity.endswith(("_x", "_y"))
            rows.append({"Quantity": label}
                        | {name.replace("DGSEM K=8 ", ""): shown(va.value(box, Ra=ra, solution=name,
                                                                          quantity=quantity), quantity)
                           for name in degrees}
                        | {"Ouertatani et al.": shown(reference, quantity),
                           "p=8 less theirs": signed(finest - reference, 4) if positional
                           else percent(va.relative(finest, reference))})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
st.markdown(
    "At degree 8 the Nusselt numbers are within 0.01% of Ouertatani et al.'s at Ra = 10⁴ and "
    "10⁵ and 0.07% above them at 10⁶, as MAC2's extrapolations in the package's example are. "
    "The velocity maxima agree with theirs to 0.01% at 10⁵ and lie below them at 10⁴ and 10⁶, "
    "where MAC2's lie as far below: the two discretizations agree with each other better than "
    "with Ouertatani et al. At 10⁶ the boundary layers are too thin for degree 4.")
provenance("rayleigh_benard_box.csv")

st.header("Mixed convection: the cavity with a hot lid")
st.markdown(
    "Iwatsu, Hyun & Kuwahara's (1993) lid-driven cavity, its lid hot and its floor cold, the "
    "sides insulated (Pr = 0.71). The stable stratification works against the lid's stirring, "
    "the more so as the Richardson number Gr/Re² grows. The lid's average Nusselt number:")
mixed, mixed_dg = va.read("mixed_convection.csv"), va.read("mixed_convection_dgsem.csv")
mixed_refs = va.read("mixed_convection_references.csv")
grids = list(dict.fromkeys(mixed.column("solution")))
finest_dg = list(dict.fromkeys(mixed_dg.column("solution")))[-1]
sources = list(dict.fromkeys(mixed_refs.column("source")))
rows = []
for gr in sorted(set(mixed.column("Gr"))):
    for re in sorted(set(mixed.column("Re"))):
        values = [va.value(mixed, "Nu", Re=re, Gr=gr, solution=grid) for grid in grids]
        limit, order = va.extrapolate(*values)
        row = {"Gr": power(gr), "Re": int(re)}
        row |= {grid.replace("MAC2 ", ""): f"{v:.4f}" for grid, v in zip(grids, values)}
        row |= {"Extrapolated": f"{limit:.4f}", "Order": "–" if order is None else f"{order:.2f}",
                finest_dg.replace("DGSEM ", "DGSEM, "):
                    f"{va.value(mixed_dg, 'Nu', Re=re, Gr=gr, solution=finest_dg):.4f}"}
        for name in sources:
            picked = va.rows(mixed_refs, Re=re, Gr=gr, source=name)
            row[name] = f"{picked[0]['Nu']:.2f}" if picked else "–"
        rows.append(row)
st.dataframe(pd.DataFrame(rows), hide_index=True)
st.markdown(
    "Extrapolated, the values are within 1.2% of Sharif's in five of his six cases and within "
    "2.4% of Abu-Nada & Chamkha's, and the DGSEM's at degree 8 stand where they do. Iwatsu et "
    "al.'s at Gr ≤ 10⁴ lie 4.3% to 6.2% below them, as they lie below Sharif's and Abu-Nada & "
    "Chamkha's: the later studies agree with each other, and with the package, better than "
    "with the original. At Re = 1000 and Gr = 10⁶ the layer under the lid is thinnest, MAC2 "
    "converges the most slowly and the extrapolation is the least certain.")
provenance("mixed_convection.csv")
provenance("mixed_convection_dgsem.csv")

st.header("Tall cavity: an oscillating flow")
st.markdown(
    "The differentially heated cavity of Christon, Gresho & Sutton (2002), eight times as tall "
    "as it is wide, at Ra = 3.4 × 10⁵. Not far below this Rayleigh number the steady flow loses "
    "its stability, and here it oscillates. On the DGSEM's 4 × 32 elements of degree 6, from "
    "rest to t = 1200, the temperature at point 1, near the top of the hot wall:")
history = va.read("tall_cavity_history.csv")
frame = pd.DataFrame(va.rows(history))
left, right = st.columns(2)
for column, series, title, story in (
        (left, "run", "θ at point 1 over the run",
         "After the start the oscillation decays, then grows and levels off."),
        (right, "last 20", "θ at point 1 over the last 20 time units",
         "The oscillation, levelled off: about six periods.")):
    with column:
        picked = frame[frame["series"] == series]
        chart = alt.Chart(picked).mark_line(color=TEAL).encode(
            x=alt.X("t:Q", title="t"), y=alt.Y("theta1:Q", title="θ₁"),
            tooltip=[alt.Tooltip("t:Q", format=".2f"), alt.Tooltip("theta1:Q", format=".4f")])
        described(chart.properties(title=title),
                  f"{title}: {len(picked)} samples from t = {picked['t'].min():.0f} to "
                  f"{picked['t'].max():.0f}. {story}", picked[["t", "theta1"]].rename(columns={"theta1": "θ₁"}))
tall, tall_refs = va.read("tall_cavity.csv"), va.read("tall_cavity_references.csv")
rows = []
for quantity, label in TALL.items():
    found = va.rows(tall, quantity=quantity)[0]
    reference = va.rows(tall_refs, quantity=quantity)[0]
    rows.append({"Quantity": label, "Mean": f"{found['mean']:.6g}",
                 "Amplitude": f"{found['amplitude']:.4g}",
                 "Reference mean": f"{reference['mean']:.6g}",
                 "Reference amplitude": f"{reference['amplitude']:.4g}",
                 "Source": reference["source"]})
st.dataframe(pd.DataFrame(rows), hide_index=True)
period = va.rows(tall, quantity="theta1")[0]["period"]
st.markdown(
    f"Over t = 1000 to 1200 θ at point 1 oscillates with a period of {period:.4f}, against Xin "
    f"& Le Quéré's {va.TALL_CAVITY_PERIOD} ({100 * va.relative(period, va.TALL_CAVITY_PERIOD):+.2f}%). "
    "The means of θ₁ and Nu agree with theirs to 0.08% and 0.01%, and u₁'s is 1.9% low; the "
    "amplitudes are 5% to 13% smaller, and converge slowly, since near the onset of the oscillation they grow as the square root of "
    "the distance from it and the discretization's error moves the onset. The package's "
    "example finds degree 8 within 1.5% of every amplitude, and MAC2 still 14% to 16% short "
    "on 128 × 1024 cells, and steady on 32 × 256. ΔP₁₄'s mean has the opposite sign to the "
    "published tables' at nearly their magnitude, as in Gresho & Sutton's own preprint: the "
    "tables presumably give it the other way round.")
provenance("tall_cavity.csv")
