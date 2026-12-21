"""Non-Newtonian fluids in the validation gallery: the lid-driven cavity filled with a Bingham
plastic against Syrakos, Georgiou & Alexandrou (2013, 2014), and with power-law fluids against
Neofytou (2005), Li et al. (2014) and Bell & Surana (1994).

The results come from data/, through validation, which the tests check without
Streamlit.
"""

import altair as alt
import pandas as pd
import streamlit as st

import validation as va
from charts import ORANGE, TEAL, described, profile, provenance

REPOSITORY = "https://github.com/Yuvraj2710/IncompressibleCFD"
EXAMPLE = f"{REPOSITORY}/tree/master/examples/non_newtonian_cavity"
SOURCE = f"{REPOSITORY}/blob/master/src/viscosity.jl"
NS = (64, 128, 256)
UNYIELDED = "#cfd6d6"


def fitted(rows: int) -> int:
    """The height of a table that shows all its rows."""
    return 36 * (rows + 1) + 3


def field(frame: pd.DataFrame, value: str, title: str, colour, summary: str,
          shown: pd.DataFrame) -> None:
    """A map over the cavity of a field on 64 × 64 blocks of cells."""
    half = 1 / 128 * 1.05            # the cells overlap a little, to leave no seams
    frame = frame.assign(x1=(frame["x"] - half).clip(0, 1), x2=(frame["x"] + half).clip(0, 1),
                         y1=(frame["y"] - half).clip(0, 1), y2=(frame["y"] + half).clip(0, 1))
    chart = alt.Chart(frame).mark_rect().encode(
        x=alt.X("x1:Q", title="x", scale=alt.Scale(domain=[0, 1], nice=False)), x2="x2:Q",
        y=alt.Y("y1:Q", title="y", scale=alt.Scale(domain=[0, 1], nice=False)), y2="y2:Q",
        color=colour,
        tooltip=[alt.Tooltip("x:Q", format=".3f"), alt.Tooltip("y:Q", format=".3f"),
                 alt.Tooltip(f"{value}:Q", format=".3f")])
    # The sizes are the whole chart's, its title, axes and legend included: the cavity is square
    described(chart.properties(title=title, height=360), summary, shown, width=400)


def yield_map(name: str, where: str) -> None:
    """Where the plastic is unyielded, grey, and how far beyond its yield stress it is elsewhere."""
    frame = pd.DataFrame(va.rows(va.read(name)))
    yielded = alt.condition(
        "datum.log10_stress <= 0", alt.value(UNYIELDED),
        alt.Color("log10_stress:Q", title="log₁₀(τ/τy)",
                  scale=alt.Scale(domain=[0, max(frame["log10_stress"].max(), 0.5)],
                                  range=["#f4f1ea", TEAL])))
    share = (frame["log10_stress"] <= 0).mean()
    field(frame, "log10_stress", f"Unyielded zones, {where}", yielded,
          f"The stress over the yield stress, τ/τy, on 256 × 256 cells {where}, averaged over 4 × 4 "
          f"of them: grey where τ ≤ τy, as Syrakos et al. draw the unyielded zones ({share:.0%} of "
          "the cavity), and darker the further beyond it.",
          frame[["x", "y", "log10_stress"]].rename(columns={"log10_stress": "log₁₀(τ/τy)"}))


def centreline(table: va.Table, reference: va.Table, theirs: str, label: str, source: str) -> None:
    ys = table.column("y")
    profile("u", "y", ([0.0] + ys[::-1] + [1.0], [0.0] + table.column("u256")[::-1] + [1.0]),
            ([0.0] + ys[::-1] + [1.0], [0.0] + va.at_heights(reference, ys)[theirs][::-1] + [1.0]),
            label, source, "x = 0.5", upright=True)


st.title("Non-Newtonian fluids")
st.markdown(
    "The lid-driven cavity, its lid sliding at u = 1, filled with fluids whose viscosity depends "
    "on the strain rate γ̇ = √(2 S:S): a Bingham plastic, which flows only where its stress "
    "exceeds a yield stress, and power-law fluids, which thin or thicken as they shear. Each is "
    "`WithViscosity(LidDrivenCavity(Re = Re), model)` with a model of the package's "
    f"[viscosity.jl]({SOURCE}), run by its [example]({EXAMPLE}) with MAC2's central convection "
    "and RK3CN to a steady state on 64, 128 and 256 cells across. The errors are in L∞: the "
    "largest difference along a profile, or the larger of a vortex centre's two offsets.")

st.header("Bingham plastic")
st.markdown(
    "Papanastasiou's (1987) regularization makes the viscosity smooth everywhere, "
    "μ(γ̇) = μ + τy (1 − e^(−mγ̇))/γ̇, very large where the plastic barely moves. In the cavity's "
    "units the model is `Bingham(viscosity = 1/Re, yield_stress = Bn/Re, regularization = M)`, "
    "with the Bingham number Bn = τy L/(μU) and M = mU/L = 400, as Syrakos et al. take it. "
    "Creeping flow, Re = 0, takes Re = 10⁻⁶, which changes the velocity by about 10⁻⁶.")

st.subheader("Creeping flow, Bn = 2")
creeping, syrakos2013 = va.read("bingham_creeping.csv"), va.read("syrakos2013_bn2.csv")
ys = creeping.column("y")
theirs = va.at_heights(syrakos2013, ys)
ours = {N: creeping.column(f"u{N}") for N in NS}
extrapolated = [c + (c - b) / 3 for b, c in zip(ours[128], ours[256])]
their_extrapolated = [c + (c - b) / 3 for b, c in zip(theirs["u128"], theirs["u256"])]
left, right = st.columns(2)
with left:
    centreline(creeping, syrakos2013, "u256", "MAC2, 256 × 256",
               "Syrakos, Georgiou & Alexandrou (2013), 256 × 256")
with right:
    yield_map("bingham_creeping_field.csv", "in creeping flow at Bn = 2")
st.markdown(
    "Syrakos et al. (2013) give u on the vertical centreline on the same three grids as the "
    "package, with their own finite volumes, so the two codes are compared grid by grid, ours "
    "interpolated linearly between the faces as theirs is:")
rows = [{"Grid": f"{N} × {N}", "Largest difference from theirs": f"{va.largest_difference(ours[N], theirs[f'u{N}']):.2e}",
         "Ours, change from the grid before": "–" if N == 64 else
         f"{va.largest_difference(ours[N], ours[N // 2]):.2e}",
         "Theirs, change from the grid before": "–" if N == 64 else
         f"{va.largest_difference(theirs[f'u{N}'], theirs[f'u{N // 2}']):.2e}"} for N in NS]
rows.append({"Grid": "extrapolated from 128 and 256",
             "Largest difference from theirs": f"{va.largest_difference(extrapolated, their_extrapolated):.2e}",
             "Ours, change from the grid before": "–", "Theirs, change from the grid before": "–"})
st.dataframe(pd.DataFrame(rows), hide_index=True)
st.markdown(
    "The two codes close on each other as the grids are refined, ours changing less from grid "
    "to grid; the largest differences fall at y = 0.65 to 0.85, around the rigid plug inside "
    "the vortex. Lowering the regularization parameter on 256 × 256 cells changes u as it "
    "changes theirs, with the same sign and of the same order:")
regularization = pd.DataFrame({
    "y": [f"{y:.3f}" for y in ys],
    "u(M = 200) − u(400)": [f"{a - b:+.5f}" for a, b in zip(creeping.column("u256_M200"), ours[256])],
    "Syrakos et al.": [f"{a - b:+.5f}" for a, b in zip(theirs["u256_M200"], theirs["u256"])],
    "u(M = 100) − u(400)": [f"{a - b:+.5f}" for a, b in zip(creeping.column("u256_M100"), ours[256])],
    "Syrakos et al. ": [f"{a - b:+.5f}" for a, b in zip(theirs["u256_M100"], theirs["u256"])]})
with st.expander("The regularization's effect at each height"):
    st.dataframe(regularization, hide_index=True, height=fitted(len(regularization)))
provenance("bingham_creeping.csv")

st.subheader("Re = 1000, Bn = 10")
re1000, syrakos2014 = va.read("bingham_re1000.csv"), va.read("syrakos2014_re1000_bn10.csv")
ys = re1000.column("y")
reference = va.at_heights(syrakos2014, ys)["u"]
left, right = st.columns(2)
with left:
    centreline(re1000, syrakos2014, "u", "MAC2, 256 × 256",
               "Syrakos, Georgiou & Alexandrou (2014), 2048 × 2048")
with right:
    yield_map("bingham_re1000_field.csv", "at Re = 1000, Bn = 10")
st.markdown(
    "Syrakos et al. (2014) give u on the centreline from their 2048 × 2048 grid, and the errors "
    "of their own coarser solutions against it, so both codes are scored against the same "
    "solution; ours is interpolated with cubics through the four nearest points:")
errors = {N: va.largest_difference(re1000.column(f"u{N}"), reference) for N in NS}
theirs = va.their_errors(syrakos2014, ys)
norms = {row["N"]: row for row in va.rows(va.read("bingham_re1000_norms.csv"))}
rows = []
for N in (64, 128, 256, 512, 1024):
    row = {"Grid": f"{N} × {N}",
           "Largest error, MAC2": f"{errors[N]:.2e}" if N in errors else "–",
           "Order": f"{va.orders([N // 2, N], [errors[N // 2], errors[N]])[1]:.2f}"
           if N in errors and N > 64 else "–",
           "Largest error, Syrakos et al.": f"{theirs[N]:.2e}" if N in theirs else "–"}
    for name, label in (("u", "mean |u|"), ("v", "mean |v|")):
        row[f"{label} against theirs"] = (
            f"{100 * va.relative(norms[N][name], va.SYRAKOS_NORMS[name]):+.2f}%" if N in norms else "–")
    rows.append(row)
st.dataframe(pd.DataFrame(rows), hide_index=True)
st.markdown(
    "The package's 128 × 128 solution is about as accurate as their 256 × 256 one, and its "
    "256 × 256 one more accurate than their 512 × 512. Their errors, from their table's "
    "percentages of u, are as accurate as those percentages' two decimals. The plastic is "
    "unyielded over the lower part of the cavity, where it barely moves, and in a zone inside "
    "the vortex; on 256 × 256 cells the largest error lies near the lower zone's edge, at "
    "y = 0.34. Richardson extrapolation does not help here: between y = 0.88 and 0.96 the "
    "error changes sign or grows from 128 to 256 cells. The mean speeds are Syrakos et al.'s "
    f"L¹ norms, {va.SYRAKOS_NORMS['u']} and {va.SYRAKOS_NORMS['v']} on their finest grid.")
provenance("bingham_re1000.csv")

st.header("Power-law fluids")
st.markdown(
    "A power-law fluid has the viscosity ν = K γ̇ⁿ⁻¹: it thins as it shears for n < 1, thickens "
    "for n > 1, and is Newtonian for n = 1. With Re = U²⁻ⁿLⁿ/K the model is "
    "`PowerLaw(consistency = 1/Re, index = n)`; a shear-thinning fluid's viscosity, infinite "
    "where it does not shear, is capped at 100K, which binds only in the floor's corners. The "
    "primary vortex: the stream function's minimum ψ, and where it lies, against Neofytou's "
    "(2005) finite volumes, Li et al.'s (2014) lattice Boltzmann solution and Bell & Surana's "
    "(1994) finite elements:")
found, references = va.read("power_law.csv"), va.read("power_law_references.csv")
cases = list(dict.fromkeys((row["Re"], row["n"]) for row in va.rows(found)))
rows = []
for re, n in cases:
    vortex = {row["N"]: row for row in va.rows(found, Re=re, n=n)}
    psi = [vortex[N]["psi"] for N in NS]
    _, order = va.extrapolate(*psi)
    finest = vortex[NS[-1]]
    row = {"Re": re, "n": n} | {f"ψ, N={N}": f"{v:.5f}" for N, v in zip(NS, psi)}
    row["Order"] = "–" if order is None else f"{order:.2f}"
    for name in ("Li et al. (2014)", "Bell & Surana (1994)"):
        given = va.rows(references, Re=re, n=n, source=name)
        row[f"ψ, {name}"] = f"{given[0]['psi']:.4f}" if given and given[0]["psi"] == given[0]["psi"] else "–"
    row["Centre, N=256"] = f"{finest['x']:.4f}, {finest['y']:.4f}"
    for name in ("Neofytou (2005)", "Li et al. (2014)"):
        given = va.rows(references, Re=re, n=n, source=name)[0]
        row[f"From {name.split(' (')[0]}"] = (
            f"{va.offset(finest['x'], finest['y'], given['x'], given['y']):.4f}")
    rows.append(row)
st.dataframe(pd.DataFrame(rows), hide_index=True)
offsets = [(va.offset(row["x"], row["y"], a["x"], a["y"]))
           for row in va.rows(found, N=NS[-1])
           for a in va.rows(references, Re=row["Re"], n=row["n"], source="Neofytou (2005)")]
neofytou_li = max(va.offset(a["x"], a["y"], b["x"], b["y"]) for re, n in cases
                  for a in va.rows(references, Re=re, n=n, source="Neofytou (2005)")
                  for b in va.rows(references, Re=re, n=n, source="Li et al. (2014)"))
st.markdown(
    f"On 256 × 256 cells the vortex centres lie within {max(offsets):.4f} of Neofytou's in all "
    f"seven cases, about as far apart as Neofytou's and Li et al.'s lie ({neofytou_li:.4f}). ψ "
    "is 1.2% to 2.2% stronger than Li et al.'s in the five cases they give, the Newtonian one "
    "included, and within 0.5% of Bell & Surana's: Li et al.'s own comparison puts theirs 0.7% "
    "and 1.5% below Bell & Surana's. ψ converges at second order except where the fluid thins "
    "most, at n = 0.5; at Re = 100, n = 1.5 it changes too little from grid to grid for its "
    "order to mean anything.")
viscosity = pd.DataFrame(va.rows(va.read("power_law_viscosity.csv")))
bound = max(abs(viscosity["log10_nu"].min()), viscosity["log10_nu"].max())
colours = alt.Color("log10_nu:Q", title="log₁₀(ν/K)",
                    scale=alt.Scale(domain=[-bound, 0, bound], range=[TEAL, "#f4f1ea", ORANGE]))
for column, n, story in zip(
        st.columns(2), (0.5, 1.5),
        ("thinnest under the lid, and at the cap in the floor's corners",
         "thickest under the lid, and thinnest in the floor's corners and inside the vortex")):
    with column:
        picked = viscosity[viscosity["n"] == n]
        field(picked, "log10_nu", f"The viscosity at Re = 100, n = {n}", colours,
              f"log₁₀ of the viscosity over the consistency K at Re = 100, n = {n}, on 128 × 128 "
              f"cells averaged over 2 × 2 of them: {story}.",
              picked[["x", "y", "log10_nu"]].rename(columns={"log10_nu": "log₁₀(ν/K)"}))
provenance("power_law.csv")
