"""The app's pages, driven by Streamlit's testing API.

They need the app's requirements, requirements.txt, so these tests skip themselves
without them.
"""

import json
import re
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("streamlit")

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import api
import julia_script as js
import live_run
import model_equations as me
import validation as va
from charts import ORANGE, TEAL


def start():
    return AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()


def test_the_app_opens_at_getting_started():
    at = start()
    assert not at.exception
    assert at.title[0].value == "Getting started"
    headers = [header.value for header in at.header]
    assert headers == ["What it models", "How it discretizes", "Install and run", "More"]


def test_getting_started_shows_the_equations_and_how_to_run_them():
    at = start()
    assert any(r"\nabla\cdot\mathbf{u} = 0" in latex.value for latex in at.latex)
    julia = [code.value for code in at.code if code.language == "julia"]
    assert any("Pkg.add(url = \"https://github.com/Yuvraj2710/IncompressibleCFD\")" in code
               for code in julia)
    assert any("simulate(LidDrivenCavity(Re = 100.0), MAC2(128), RK3CN())" in code
               for code in julia)


def test_the_sidebar_reports_a_bug_on_the_page_on_show():
    at = start()
    buttons = {button.proto.label: button.proto.url
               for button in at.sidebar.get("link_button")}
    assert set(buttons) == {"Report a bug", "Open an issue"}
    body = parse_qs(urlsplit(buttons["Report a bug"]).query)["body"][0]
    assert "- Page: Getting started" in body
    assert buttons["Open an issue"].endswith("/issues/new/choose")



def test_getting_started_links_to_the_model_equations_page():
    at = start()
    assert [link.proto.page for link in at.main.get("page_link")] == ["model-equations"]


# ── the lid-driven cavity ────────────────────────────────────────────────────

def cavity_page():
    return start().switch_page("cavity_page.py").run()


def test_the_navigation_puts_the_cavity_in_the_validation_gallery():
    source = (APP / "streamlit_app.py").read_text()
    gallery = source[source.index('"Validation gallery"'):]
    assert 'st.Page("cavity_page.py"' in gallery and 'url_path="lid-driven-cavity"' in gallery


def test_the_cavity_page_shows_the_profiles_and_errors_of_both_references():
    at = cavity_page()
    assert not at.exception
    assert at.title[0].value == "Lid-driven cavity"
    headers = [header.value for header in at.main.header]
    assert headers == ["Re = 100, against Ghia, Ghia & Shin (1982)",
                       "Re = 1000, against Botella & Peyret (1998)"]
    # Two profiles at each Reynolds number, then the convergence at Re = 1000
    assert len(at.main.get("vega_lite_chart")) == 5
    captions = [caption.value for caption in at.main.caption]
    assert sum(caption.startswith("Worked out beforehand by") for caption in captions) == 2
    assert any("orders between 1.77 and 2.08" in caption for caption in captions)


def test_the_cavity_tables_hold_the_committed_results():
    at = cavity_page()
    deviations, errors, extrema = [frame.value for frame in at.main.dataframe
                                   if "Solution" in frame.value or "N" in frame.value]
    table = va.read("cavity_re100_deviations.csv")
    assert list(deviations["Solution"]) == table.column("solution")
    assert list(deviations["e_u"]) == table.column("u")
    found = va.read("cavity_re1000_errors.csv")
    assert list(errors["N"]) == found.column("N") == [64, 128, 256]
    assert list(errors["order_u"]) == ["–", "1.97", "2.08"]
    assert list(extrema["Solution"]) == ["MAC2, 64 × 64", "MAC2, 128 × 128", "MAC2, 256 × 256",
                                         "Papadopoulos"]


# ── the backward-facing step ─────────────────────────────────────────────────

def step_page():
    return start().switch_page("step_page.py").run()


def test_the_step_page_shows_the_eddies_and_the_profiles():
    at = step_page()
    assert not at.exception
    assert at.title[0].value == "Backward-facing step"
    assert [header.value for header in at.main.header] == [
        "The eddies, against Gartling (1990)", "Profiles, against Erturk (2008)"]
    # The stream function, the points' convergence, and u and v at each of three stations
    assert len(at.main.get("vega_lite_chart")) == 2 + 6
    assert [tab.label for tab in at.main.tabs] == ["x = 3", "x = 7", "x = 15"]
    captions = [caption.value for caption in at.main.caption]
    assert sum(caption.startswith("Worked out beforehand by") for caption in captions) == 3


def test_the_step_tables_hold_the_committed_results():
    at = step_page()
    points, = [frame.value for frame in at.main.dataframe if "error in x₁" in frame.value]
    found = va.read("step_re800_points.csv")
    assert list(points["Solution"]) == (found.column("solution")
                                        + va.read("step_re800_dgsem_points.csv").column("solution"))
    assert list(points["x₁"])[:3] == found.column("x1")
    assert points["error in x₁"].iloc[0] == pytest.approx(abs(found.column("x1")[0] - 6.10))
    references, = [frame.value for frame in at.main.dataframe
                   if "Solution" in frame.value and "x₁" in frame.value
                   and list(frame.value["Solution"])[:1] == ["Gartling (1990)"]]
    assert list(references["x₁"]) == ["6.1000", "6.1000", "6.0950", "6.0900"]
    centres, = [frame.value for frame in at.main.dataframe if "ψ lower" in frame.value]
    gresho = centres[centres["Solution"] == "Gresho et al. (1993)"].iloc[0]
    assert (gresho["ψ lower"], gresho["x lower"]) == ("-0.0342", "–")


def test_the_navigation_puts_the_step_after_the_cavity():
    source = (APP / "streamlit_app.py").read_text()
    assert source.index('"cavity_page.py"') < source.index('"step_page.py"')
    assert 'url_path="backward-facing-step"' in source



# ── natural and mixed convection ─────────────────────────────────────────────

def convection_page():
    return start().switch_page("convection_page.py").run()


def test_the_convection_page_shows_each_case_from_the_data():
    at = convection_page()
    assert not at.exception
    assert at.title[0].value == "Natural and mixed convection"
    assert [header.value for header in at.main.header] == [
        "Differentially heated cavity", "Rayleigh–Bénard convection",
        "Mixed convection: the cavity with a hot lid", "Tall cavity: an oscillating flow"]
    assert [tab.label for tab in at.main.tabs] == [
        "Ra = 10³", "Ra = 10⁴", "Ra = 10⁵", "Ra = 10⁶", "Ra = 10⁴", "Ra = 10⁵", "Ra = 10⁶"]
    # A temperature map for each Ra, and the two views of θ₁'s history
    assert len(at.main.get("vega_lite_chart")) == 4 + 2
    captions = [caption.value for caption in at.main.caption]
    assert sum(caption.startswith("Worked out beforehand by") for caption in captions) == 7


def test_the_convection_tables_hold_the_committed_results():
    at = convection_page()
    frames = [frame.value for frame in at.main.dataframe]
    heated = [frame for frame in frames if "Extrapolated less the best reference" in frame]
    assert len(heated) == 4
    found = va.read("heated_cavity.csv")
    nu = heated[3][heated[3]["Quantity"] == "Nu, hot wall"].iloc[0]
    assert nu["N=256"] == f"{va.value(found, Ra=1e6, solution='MAC2 N=256', quantity='Nu'):.6g}"
    assert nu["Le Quéré (1991)"] == "8.825"
    onset, = [frame for frame in frames if "Ra_c" in frame]
    assert list(onset["Solution"]) == va.read("rayleigh_benard_onset.csv").column("solution")
    mixed, = [frame for frame in frames if "Gr" in frame]
    assert len(mixed) == 9 and "Sharif (2007)" in mixed
    tall, = [frame for frame in frames if "Reference amplitude" in frame]
    assert list(tall["Source"])[:2] == ["Xin & Le Quéré", "Xin & Le Quéré"]


def test_the_navigation_puts_convection_after_the_step():
    source = (APP / "streamlit_app.py").read_text()
    assert source.index('"step_page.py"') < source.index('"convection_page.py"')
    assert 'url_path="natural-and-mixed-convection"' in source


# ── non-Newtonian fluids ─────────────────────────────────────────────────────

def non_newtonian_page():
    return start().switch_page("non_newtonian_page.py").run()


def test_the_non_newtonian_page_shows_each_case_from_the_data():
    at = non_newtonian_page()
    assert not at.exception
    assert at.title[0].value == "Non-Newtonian fluids"
    assert [header.value for header in at.main.header] == ["Bingham plastic", "Power-law fluids"]
    assert [sub.value for sub in at.main.subheader] == ["Creeping flow, Bn = 2", "Re = 1000, Bn = 10"]
    # Each Bingham case's profile and unyielded zones, and two power-law fluids' viscosity
    assert len(at.main.get("vega_lite_chart")) == 6
    captions = [caption.value for caption in at.main.caption]
    assert sum(caption.startswith("Worked out beforehand by") for caption in captions) == 3


def test_the_non_newtonian_tables_hold_the_committed_results():
    at = non_newtonian_page()
    frames = [frame.value for frame in at.main.dataframe]
    creeping, = [frame for frame in frames if "Theirs, change from the grid before" in frame]
    found = va.read("bingham_creeping.csv")
    theirs = va.at_heights(va.read("syrakos2013_bn2.csv"), found.column("y"))
    assert creeping["Largest difference from theirs"].iloc[2] == (
        f"{va.largest_difference(found.column('u256'), theirs['u256']):.2e}")
    re1000, = [frame for frame in frames if "Largest error, Syrakos et al." in frame]
    assert list(re1000["Grid"]) == [f"{N} × {N}" for N in (64, 128, 256, 512, 1024)]
    power, = [frame for frame in frames if "Centre, N=256" in frame]
    assert len(power) == 7 and list(power["n"])[:4] == [0.5, 0.75, 1.0, 1.5]


def test_the_navigation_puts_non_newtonian_fluids_after_convection():
    source = (APP / "streamlit_app.py").read_text()
    assert source.index('"convection_page.py"') < source.index('"non_newtonian_page.py"')
    assert 'url_path="non-newtonian-fluids"' in source


# ── turbulent flows ──────────────────────────────────────────────────────────

def turbulent_page():
    return start().switch_page("turbulent_page.py").run()


def test_the_turbulent_page_shows_the_channel_from_the_data():
    at = turbulent_page()
    assert not at.exception
    assert at.title[0].value == "Turbulent flows"
    assert [header.value for header in at.main.header] == [
        "Turbulent channel", "Turbulent backward-facing step", "Free shear flows",
        "Turbulent tall cavity"]
    assert [tab.label for tab in at.main.tabs] == [
        f"Re_τ ≈ {re_tau}" for re_tau in (1000, 2000, 5200, 180, 395, 550, 590)] + [
        f"x/H = {x}" for x in (-4, 1, 4, 6, 10)] + ["Mixing layer", "Plane jet"] + [
        f"y/H = {h}" for h in (0.1, 0.5, 0.9)]
    # U⁺ at each Re_τ of the wall functions, U⁺ and k⁺ at each of the sublayer's, and the
    # step's u and −u'v' at each station with its skin friction, and the velocity and the eddy
    # viscosity across each free shear flow, and the tall cavity's v and θ at three heights
    # with the hot plate's Nusselt number
    assert len(at.main.get("vega_lite_chart")) == 3 + 2 * 4 + 2 * 5 + 1 + 2 * 2 + 2 * 3 + 1
    captions = [caption.value for caption in at.main.caption]
    assert sum(caption.startswith("Worked out beforehand by") for caption in captions) == 5


def test_spalart_allmaras_carries_no_k_to_chart():
    at = turbulent_page()
    at.selectbox(key="channel_model").select("Spalart-Allmaras").run()
    assert not at.exception
    assert len(at.main.get("vega_lite_chart")) == 3 + 4 + 2 * 5 + 1 + 2 * 2 + 2 * 3 + 1
    assert len(at.main.info) == 4


def test_the_turbulent_tables_hold_the_committed_results():
    at = turbulent_page()
    frames = [frame.value for frame in at.main.dataframe]
    wall, = [frame for frame in frames if "against Dean" in frame]
    runs = va.read("turbulent_channel_wall.csv")
    assert list(wall["N_y"]) == runs.column("Ny")
    assert list(wall["U_b⁺"]) == [f"{ub:.3f}" for ub in runs.column("Ub")]
    resolved, = [frame for frame in frames if "N_y = 256" in frame]
    # Each model at each Re_τ, and the DNS's own row
    assert len(resolved) == 4 * (len(va.CHANNEL_MODELS) + 1)
    chien = resolved[resolved["Model"] == "Chien"].iloc[0]
    ub = va.value(va.read("turbulent_channel_low_re.csv"), "Ub", Re_tau=178.12, model="Chien",
                  Ny=256)
    assert chien["N_y = 256"] == f"{ub:.3f}"
    assert resolved[resolved["Model"] == "Spalart–Allmaras"].iloc[0]["k⁺ peak"] == "–"


def test_the_step_shows_each_grid_against_the_measurements():
    at = turbulent_page()
    frames = [frame.value for frame in at.main.dataframe]
    grids, = [frame for frame in frames if "Re_θ" in frame]
    runs = va.read("turbulent_step.csv")
    assert list(grids["Level"]) == ["0", "1", "2", "Driver & Seegmiller"]
    assert list(grids["x_r"])[:3] == [f"{x:.3f}" for x in runs.column("x_r")]
    assert list(grids["x_r"])[3] == "6.26 ± 0.10"
    deviations, = [frame for frame in frames if "x/H = −4" in frame]
    assert list(deviations["x/H = 10"]) == [f"{d:.3f}" for d in runs.column("dev_10")]
    peaks, = [frame for frame in frames if "k-ε (at y/H)" in frame]
    assert list(peaks["x/H"]) == ["1", "4", "6", "10"]
    # The finest grid at first; a coarser one changes the profiles and the peaks
    level = at.selectbox(key="step_level")
    assert level.value == 2
    level.select(0).run()
    assert not at.exception
    peaks, = [frame.value for frame in at.main.dataframe if "k-ε (at y/H)" in frame.value]
    found = va.rows(va.read("turbulent_step_peaks.csv"), level=0)
    assert list(peaks["k-ε (at y/H)"]) == [f"{row['uv']:.5f} ({row['y_H']:.2f})" for row in found]


def test_the_free_shear_flows_show_each_model_s_spreading_rates_and_profiles():
    at = turbulent_page()
    frames = [frame.value for frame in at.main.dataframe]
    rates, = [frame for frame in frames if "TM 110446" in frame]
    found = va.read("free_shear_flows.csv")
    assert list(rates["Model"]) == ["k-ε", "k-ω", "SST", "Spalart–Allmaras"] * 2
    jet = rates[(rates["Flow"] == "plane jet") & (rates["Model"] == "k-ε")].iloc[0]
    rate = va.value(found, "rate", flow="plane jet", model="k-epsilon", n=6401)
    assert jet["n = 6401"] == f"{rate:.6f}"
    assert jet["TM 110446"] == "0.108" and jet["Measured"] == "0.1 to 0.11"
    assert list(rates["Measured"])[0] == "0.115 ± 10%"
    free, = [frame for frame in frames if "N∞ = 1e-08" in frame]
    assert len(free) == 8 and len(free.columns) == 2 + 6
    # Another model changes the profiles
    at.selectbox(key="shear_model").select("Spalart-Allmaras").run()
    assert not at.exception


def test_the_tall_cavity_shows_each_model_s_nusselt_number_and_profiles():
    at = turbulent_page()
    frames = [frame.value for frame in at.main.dataframe]
    runs, = [frame for frame in frames if "max |Δθ|" in frame]
    found = va.read("turbulent_tall_cavity.csv")
    assert list(runs["Model"]) == [*(va.CHANNEL_MODELS[row["model"]]
                                     for row in va.rows(found, case="lo")), "Betts & Bokhari"]
    assert list(runs["Nu"])[:5] == [f"{row['Nu']:.2f}" for row in va.rows(found, case="lo")]
    peaks, = [frame for frame in frames if "v up, measured" in frame]
    assert len(peaks) == 9
    # The higher Rayleigh number and another model change the tables
    at.selectbox(key="cavity_case").select("hi").run()
    at.selectbox(key="cavity_model").select("SST").run()
    assert not at.exception
    runs, = [frame.value for frame in at.main.dataframe if "max |Δθ|" in frame.value]
    assert list(runs["Nu"])[:5] == [f"{row['Nu']:.2f}" for row in va.rows(found, case="hi")]
    # The measurements are cited, not reproduced
    text = " ".join(markdown.value for markdown in at.main.markdown)
    assert "CC BY-NC-SA 4.0" in text and "does not reproduce them" in text


# ── two-phase flows ──────────────────────────────────────────────────────────

def two_phase_page():
    return start().switch_page("two_phase_page.py").run()


def test_the_two_phase_page_shows_the_drop_and_the_wave_from_the_data():
    at = two_phase_page()
    assert not at.exception
    assert at.title[0].value == "Two-phase flows"
    assert [header.value for header in at.main.header] == ["Static drop", "Capillary wave"]
    assert len(at.main.get("vega_lite_chart")) == 2
    captions = [caption.value for caption in at.main.caption]
    assert sum(caption.startswith("Worked out beforehand by") for caption in captions) == 2
    frames = [frame.value for frame in at.main.dataframe]
    drop, = [frame for frame in frames if "max |u|, end" in frame]
    runs = va.read("static_drop.csv")
    assert list(drop["Δp"]) == [f"{jump:.4f}" for jump in runs.column("jump")]
    assert list(drop["Order"]).count("–") == 5         # each method's and pair of fluids' first
    wave, = [frame for frame in frames if "Largest difference / a₀" in frame]
    assert list(wave["Largest difference / a₀"]) == [
        f"{e:.4f}" for e in va.read("capillary_wave.csv").column("error")]


def test_the_wave_s_chart_follows_its_grid():
    at = two_phase_page()
    assert at.selectbox(key="wave_grid").value == 256
    at.selectbox(key="wave_grid").select(32).run()
    assert not at.exception
    error = va.value(va.read("capillary_wave.csv"), "error", N=32)
    assert any("32 × 96 cells" in caption.value and f"{error:.4f} a₀" in caption.value
               for caption in at.main.caption)


def test_the_navigation_puts_two_phase_flows_after_turbulent_flows():
    source = (APP / "streamlit_app.py").read_text()
    assert source.index('"turbulent_page.py"') < source.index('"two_phase_page.py"')
    assert 'url_path="two-phase-flows"' in source


def test_the_navigation_puts_turbulent_flows_after_non_newtonian_fluids():
    source = (APP / "streamlit_app.py").read_text()
    assert source.index('"non_newtonian_page.py"') < source.index('"turbulent_page.py"')
    assert 'url_path="turbulent-flows"' in source


# ── verification ─────────────────────────────────────────────────────────────

def verification_page():
    return start().switch_page("verification_page.py").run()


def test_the_verification_page_shows_the_orders_in_space_and_time():
    at = verification_page()
    assert not at.exception
    assert at.title[0].value == "Verification"
    assert [header.value for header in at.main.header] == [
        "In space", "In time", "Flows with exact solutions", "With a turbulence model"]
    # Velocity and pressure in space, the time schemes on three discretizations, and each
    # turbulence model's fields
    assert len(at.main.get("vega_lite_chart")) == 2 + 3 + 6
    assert [tab.label for tab in at.main.tabs] == list(
        dict.fromkeys(va.read("exact_solutions.csv").column("solution"))) + [
        "k-ε", "Launder–Sharma", "Chien", "k-ω", "SST", "Spalart–Allmaras"]
    captions = [caption.value for caption in at.main.caption]
    assert sum(caption.startswith("Worked out beforehand by") for caption in captions) == 4


def test_the_verification_tables_hold_the_committed_errors():
    at = verification_page()
    frames = [frame.value for frame in at.main.dataframe]
    space, = [frame for frame in frames if "Formal order" in frame and "Solution" in frame]
    mac2 = space[space["Discretization"] == "MAC2 central"].iloc[0]
    _, errors = va.series(va.read("mms_space.csv"), "n", "velocity", solution="MAC2 central",
                          flow="default")
    assert mac2["Velocity error, finest"] == f"{errors[-1]:.2e}"
    time, = [frame for frame in frames if "Scheme" in frame]
    assert list(time["Formal order"])[:4] == ["1", "2", "3", "2"]
    exact = [frame for frame in frames if "Orders away" in frame]
    assert len(exact) == len(set(va.read("exact_solutions.csv").column("solution")))
    assert len(exact[0]) == 7
    turbulence = [frame for frame in frames if "Field" in frame]
    assert len(turbulence) == 6
    # The k-ε model's velocity, pressure, k and ε, then with c too
    assert list(turbulence[0]["Field"]) == ["velocity", "pressure", "k", "ε"] * 2 + ["c"]
    _, errors = va.series(va.read("mms_turbulence.csv"), "n", "error", model="k-epsilon",
                          scalar="none", field="k")
    assert list(turbulence[0]["Error, finest"])[2] == f"{errors[-1]:.2e}"


def test_the_navigation_puts_verification_with_the_package():
    source = (APP / "streamlit_app.py").read_text()
    assert source.index('"equations_page.py"') < source.index('"verification_page.py"')
    assert source.index('"verification_page.py"') < source.index('"Validation gallery"')


# ── the API reference ────────────────────────────────────────────────────────

def api_page(**query):
    at = start()
    for key, value in query.items():
        at.query_params[key] = value
    return at.switch_page("api_page.py").run()


def test_the_api_reference_lists_every_exported_name():
    at = api_page()
    assert not at.exception
    assert at.title[0].value == "API reference"
    labels = [expander.label for expander in at.main.expander]
    assert labels == [f"`{e['name']}` · {e['kind']}" for e in api.load()["names"]]


def test_the_search_narrows_the_list():
    at = api_page()
    at.text_input(key="api_search").input("papanastasiou").run()
    assert [expander.label for expander in at.main.expander] == ["`Bingham` · type"]
    at.multiselect(key="api_kinds").select("function").run()
    assert not at.main.expander


def test_a_name_in_the_address_opens_its_entry():
    at = api_page(name="MAC2")
    assert [header.value for header in at.main.header] == ["MAC2"]
    assert any("cells along x" in str(frame.value.values) for frame in at.main.dataframe)
    at.button[0].click().run()
    assert not at.main.header and "name" not in at.query_params


def test_a_name_the_package_does_not_export_is_reported():
    at = api_page(name="NoSuchName")
    assert not at.exception and "exports no name" in at.warning[0].value


def test_each_link_of_the_symbol_table_opens_its_entry():
    names = {api.name_of(r) for r in (APP / "julia" / "references.txt").read_text().split()}
    names.discard(None)
    table = "\n".join(me.symbol_table(o, link=api.link) for o in [me.Options()])
    for address in re.findall(r"\]\((api-reference\?name=[^)]+)\)", table):
        query = parse_qs(urlsplit(address).query)
        at = api_page(name=query["name"][0])
        assert [header.value for header in at.main.header] == query["name"]
    for name in sorted(names):
        at = api_page(name=name)
        assert not at.exception and [header.value for header in at.main.header] == [name]


def test_the_navigation_puts_the_api_reference_with_the_package():
    source = (APP / "streamlit_app.py").read_text()
    assert source.index('"equations_page.py"') < source.index('"api_page.py"')
    assert source.index('"api_page.py"') < source.index('"Validation gallery"')
    assert f'url_path="{api.PAGE}"' in source

# ── the model equations page ─────────────────────────────────────────────────

def equations_page(**query):
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60)
    for name, value in query.items():
        at.query_params[name] = value
    return at.run().switch_page("equations_page.py").run()


def choose(at, name, value):
    return at.sidebar.selectbox(key=f"option_{name}").select(value).run()


def texts(at):
    return [element.value for element in at.main.markdown]


def tagged_equations(at):
    """The equations of the page with their numbers, as given to st.latex, which wraps
    each in $$ lines."""
    return [re.fullmatch(r"\$\$\n(.*)\n\$\$", latex.value, flags=re.S).group(1)
            for latex in at.main.latex]


def equations(at):
    """The equations of the page without their numbers."""
    return [re.sub(r" \\tag\{\d+\}$", "", equation) for equation in tagged_equations(at)]


def expected_equations(options):
    return [equation for section in me.sections(options) for equation in section.equations]


def options_shown(at):
    return {widget.key.removeprefix("option_")
            for widget in [*at.sidebar.selectbox, *at.sidebar.toggle] if widget.key != "example"}


def report_lines(at):
    button = at.sidebar.get("link_button")[0]
    return parse_qs(urlsplit(button.proto.url).query)["body"][0].splitlines()


def test_the_default_setup_renders_its_equations():
    at = equations_page()
    assert not at.exception
    options = me.Options()
    assert at.title[0].value == "Model equations"
    assert me.summary(options) in texts(at)
    titles = [subheader.value for subheader in at.main.subheader]
    assert titles == [section.title for section in me.sections(options)]
    assert equations(at) == expected_equations(options)
    assert [button.proto.label for button in at.get("download_button")] == [
        "Equations as LaTeX", "Setup as JSON", "Julia script"]
    assert at.button(key="make_pdf").label == "Equations as PDF"


@pytest.mark.parametrize("choices", [
    {"south": "moving"},
    {"east": "outflow", "west": "inflow"},
    {"north": "free_slip"},
    {"south": "periodic", "east": "periodic"},
])
def test_each_condition_renders_its_equations(choices):
    at = equations_page()
    for name, value in choices.items():
        choose(at, name, value)
    assert not at.exception
    assert equations(at) == expected_equations(me.normalise(me.Options(**choices)))


def test_periodic_sides_come_in_opposite_pairs_in_the_sidebar():
    at = equations_page()
    north = at.sidebar.selectbox(key="option_north")
    assert me.CONDITIONS["periodic"] not in north.options and not north.disabled
    choose(at, "south", "periodic")
    north = at.sidebar.selectbox(key="option_north")
    assert north.value == "periodic" and north.disabled


def test_the_ramp_shows_only_with_the_lid():
    at = equations_page()
    assert options_shown(at) == {"problem", "south", "east", "north", "west", "ramp", "viscosity",
                                 "density", "scalar", "discretization", "convection",
                                 "time_scheme", "x_spacing", "y_spacing"}
    choose(at, "north", "free_slip")
    assert options_shown(at) == {"problem", "south", "east", "north", "west", "viscosity",
                                 "density", "scalar", "discretization", "convection",
                                 "time_scheme", "x_spacing", "y_spacing"}


SCALAR_OPTIONS = {"scalar_south", "scalar_east", "scalar_north", "scalar_west", "source",
                  "initial", "buoyancy"}


def test_the_scalar_options_show_only_with_the_scalar():
    at = equations_page()
    assert not SCALAR_OPTIONS & options_shown(at)
    at.sidebar.toggle(key="option_scalar").set_value(True).run()
    assert SCALAR_OPTIONS <= options_shown(at)
    assert equations(at) == expected_equations(me.Options(scalar=True))


def test_the_scalar_is_periodic_with_the_flow_in_the_sidebar():
    at = equations_page()
    at.sidebar.toggle(key="option_scalar").set_value(True).run()
    choose(at, "east", "periodic")
    west = at.sidebar.selectbox(key="option_scalar_west")
    assert west.value == "periodic" and west.disabled


def test_the_buoyancy_adds_its_force_to_the_momentum_balance():
    at = equations_page()
    at.sidebar.toggle(key="option_scalar").set_value(True).run()
    at.sidebar.toggle(key="option_buoyancy").set_value(True).run()
    assert not at.exception
    assert equations(at) == expected_equations(me.Options(scalar=True, buoyancy=True))
    assert at.query_params["buoyancy"] == "yes"


@pytest.mark.parametrize("problem, own", [
    ("step", {"inlet"}), ("heated_cavity", {"ends", "viscosity"}),
    ("rayleigh_benard", {"periodic"}),
    ("turbulent_channel", {"viscosity"}), ("turbulent_step", {"viscosity"}),
])
def test_a_problem_of_the_package_leaves_only_the_discretization_to_pick(problem, own):
    at = choose(equations_page(), "problem", problem)
    assert not at.exception
    assert options_shown(at) == {"problem", *own, "discretization", "convection", "time_scheme",
                                 "x_spacing", "y_spacing"}
    assert equations(at) == expected_equations(me.Options(problem=problem))
    assert at.query_params["problem"] == problem
    if own == {"viscosity"}:
        # The k-ε model, the step's only one; the channel takes the low-Reynolds-number ones
        # too
        viscosity = at.sidebar.selectbox(key="option_viscosity")
        assert viscosity.value == "k_epsilon"
        assert viscosity.disabled == (problem == "turbulent_step")
        if problem == "turbulent_channel":
            choose(at, "viscosity", "chien")
            assert not at.exception
            assert equations(at) == expected_equations(me.Options(problem=problem,
                                                                  viscosity="chien"))
            assert at.query_params["viscosity"] == "chien"
    elif problem == "heated_cavity":
        # Conducting ends, and a model that makes it Betts & Bokhari's tall cavity
        choose(at, "ends", "conducting")
        choose(at, "viscosity", "chien")
        assert not at.exception
        assert equations(at) == expected_equations(me.normalise(me.Options(
            problem=problem, ends="conducting", viscosity="chien")))
        assert at.query_params["ends"] == "conducting"
    elif own:
        (name,) = own
        at.sidebar.toggle(key=f"option_{name}").set_value(True).run()
        assert equations(at) == expected_equations(me.Options(problem=problem, **{name: True}))


def test_the_cavity_keeps_its_sides_while_a_problem_is_picked():
    at = choose(equations_page(), "north", "free_slip")
    choose(at, "problem", "step")
    choose(at, "problem", "cavity")
    assert at.sidebar.selectbox(key="option_north").value == "free_slip"


SECOND_SCALAR_OPTIONS = {"second_scalar_south", "second_scalar_east", "second_scalar_north",
                         "second_scalar_west", "second_scalar_buoyancy"}


def test_a_second_scalar_shows_its_options_under_a_heading_of_its_own():
    at = equations_page()
    assert "second_scalar" not in options_shown(at)
    at.sidebar.toggle(key="option_scalar").set_value(True).run()
    assert "second_scalar" in options_shown(at)
    assert not SECOND_SCALAR_OPTIONS & options_shown(at)
    assert "Second scalar" in [heading.value for heading in at.sidebar.subheader]
    at.sidebar.toggle(key="option_second_scalar").set_value(True).run()
    assert SECOND_SCALAR_OPTIONS <= options_shown(at)
    at.sidebar.toggle(key="option_second_scalar_buoyancy").set_value(True).run()
    choose(at, "second_scalar_east", "neumann")
    assert not at.exception
    assert equations(at) == expected_equations(me.Options(
        scalar=True, second_scalar=True, second_scalar_east="neumann",
        second_scalar_buoyancy=True))
    assert at.query_params["second_scalar_east"] == "neumann"
    # The second goes with the first
    at.sidebar.toggle(key="option_scalar").set_value(False).run()
    assert not ({"second_scalar"} | SECOND_SCALAR_OPTIONS) & options_shown(at)
    assert "Second scalar" not in [heading.value for heading in at.sidebar.subheader]


@pytest.mark.parametrize("model", ["prescribed", "power_law", "bingham", "carreau", "k_epsilon",
                                   "launder_sharma", "chien"])
def test_each_viscosity_model_renders_its_equations(model):
    at = choose(equations_page(), "viscosity", model)
    assert not at.exception
    assert equations(at) == expected_equations(me.Options(viscosity=model))
    assert at.query_params["viscosity"] == model


def test_a_turbulence_model_goes_with_a_scalar_and_keeps_the_density_constant():
    at = choose(equations_page(), "viscosity", "k_epsilon")
    density = at.sidebar.selectbox(key="option_density")
    assert density.value == "constant" and density.disabled
    at.sidebar.toggle(key="option_scalar").set_value(True).run()
    viscosity = at.sidebar.selectbox(key="option_viscosity")
    assert not at.exception
    assert viscosity.value == "constant"
    assert me.VISCOSITIES["k_epsilon"] not in viscosity.options
    assert equations(at) == expected_equations(me.Options(scalar=True))


def test_the_density_follows_the_scalar_where_it_does_not_push():
    at = equations_page()
    assert me.DENSITIES["scalar"] not in at.sidebar.selectbox(key="option_density").options
    at.sidebar.toggle(key="option_scalar").set_value(True).run()
    choose(at, "density", "scalar")
    assert not at.exception
    assert equations(at) == expected_equations(me.Options(scalar=True, density="scalar"))
    at.sidebar.toggle(key="option_buoyancy").set_value(True).run()
    density = at.sidebar.selectbox(key="option_density")
    assert density.value == "constant" and density.disabled


def test_stretched_cells_add_the_grid():
    at = choose(equations_page(), "x_spacing", "west")
    choose(at, "y_spacing", "mapped")
    assert not at.exception
    options = me.Options(x_spacing="west", y_spacing="mapped")
    assert equations(at) == expected_equations(options)
    assert [subheader.value for subheader in at.main.subheader][-1] == "Grid"
    assert at.query_params["x_spacing"] == "west"


def uploader(at):
    return at.sidebar.get("file_uploader")[0]


def test_a_setup_file_opens_the_setup_it_names():
    options = me.EXAMPLES["Cavity heated from the side"]
    at = equations_page()
    uploader(at).set_value(("setup.json", me.to_config(options).encode(), "application/json"))
    at.run()
    assert not at.exception and not at.sidebar.error
    assert equations(at) == expected_equations(options)
    assert at.query_params["north"] == "no_slip"
    # The uploader clears, so that it names no setup the visitor then changes
    assert uploader(at).value in (None, [])


def test_a_file_that_is_not_a_setup_says_so_and_keeps_the_setup():
    at = choose(equations_page(), "east", "outflow")
    uploader(at).set_value(("notes.json", b'{"kind": "notes"}', "application/json"))
    at.run()
    assert not at.exception
    assert at.sidebar.error[0].value.startswith("notes.json: The file is not a setup file")
    assert equations(at) == expected_equations(me.Options(east="outflow"))
    at.sidebar.button(key="reset_setup").click().run()
    assert not at.sidebar.error


@pytest.mark.parametrize("scheme", ["blend", "superbee"])
def test_each_convection_scheme_renders_its_equations(scheme):
    at = choose(equations_page(), "convection", scheme)
    assert not at.exception
    assert equations(at) == expected_equations(me.Options(convection=scheme))


@pytest.mark.parametrize("scheme", ["euler", "ab2", "rk3"])
def test_each_time_scheme_renders_its_equations(scheme):
    at = choose(equations_page(), "time_scheme", scheme)
    assert not at.exception
    assert equations(at) == expected_equations(me.Options(time_scheme=scheme))


def test_a_setup_beyond_its_discretization_says_why():
    at = equations_page()
    assert not at.main.warning
    choose(at, "discretization", "mac4")
    assert not at.main.warning
    assert [subheader.value for subheader in at.main.subheader][-2:] == ["Discretization",
                                                                     "Time stepping"]
    choose(at, "north", "free_slip")
    assert not at.exception
    assert at.main.warning[0].value == ("This setup is beyond the discretization: MAC4 "
                                        "imposes the cavity's walls only.")


def test_a_scalar_setup_opens_from_its_address():
    options = me.Options(scalar=True, scalar_east="neumann", source=True)
    at = equations_page(**me.to_query(options))
    assert not at.exception
    assert equations(at) == expected_equations(options)
    choose(at, "scalar_north", "neumann")
    assert at.query_params["scalar_north"] == "neumann"


def test_a_choice_ruled_out_comes_back_when_it_is_allowed_again():
    at = choose(equations_page(), "north", "free_slip")
    choose(at, "south", "periodic")
    assert at.sidebar.selectbox(key="option_north").value == "periodic"
    choose(at, "south", "no_slip")
    assert at.sidebar.selectbox(key="option_north").value == "free_slip"


def test_the_toggles_hide_the_descriptions_and_show_the_assumptions():
    at = equations_page()
    options = me.Options()
    description = me.sections(options)[0].text
    assumptions = "\n".join(f"- {text}" for text in me.assumptions(options))
    assert description in texts(at) and assumptions not in texts(at)
    at.toggle(key="show_description").set_value(False).run()
    at.toggle(key="show_assumptions").set_value(True).run()
    assert description not in texts(at) and assumptions in texts(at)
    assert equations(at) == expected_equations(options)


def test_the_latex_of_each_equation_shows_to_copy():
    at = equations_page()
    assert not [code for code in at.main.code if code.language == "latex"]
    at.toggle(key="show_source").set_value(True).run()
    sources = [code.value for code in at.main.code if code.language == "latex"]
    assert sources == expected_equations(me.Options())


def test_each_equation_shows_its_number():
    at = equations_page()
    expected = [me.tagged(equation, number) for section, numbers in me.numbered(me.Options())
                for equation, number in zip(section.equations, numbers)]
    assert tagged_equations(at) == expected


def test_the_page_comes_in_tabs_with_the_downloads_above_them():
    at = equations_page()
    assert [tab.label.split(" ", 1)[1] for tab in at.tabs] == ["Equations", "Symbols",
                                                               "Julia script"]
    equations_tab, symbols_tab, script_tab = at.tabs
    shown = [latex.value for latex in at.main.latex]
    assert [latex.value for latex in equations_tab.latex] == shown
    table = next(markdown.value for markdown in symbols_tab.markdown
                 if markdown.value.startswith("|"))
    assert table == me.symbol_table(me.Options(), link=api.link)
    assert [code.value for code in script_tab.code] == [js.script(me.Options()).rstrip("\n")]
    # The downloads come before the tabs, so they show without scrolling
    assert not any(tab.get("download_button") for tab in at.tabs)


def test_the_page_builds_no_pdf_until_it_is_asked_for(monkeypatch):
    def refuse(options):
        raise AssertionError("the PDF was built before it was asked for")
    monkeypatch.setattr(me, "pdf_document", refuse)
    at = equations_page()
    assert not at.exception


def test_one_button_makes_the_pdf_and_another_downloads_it(monkeypatch):
    made = []

    def pdf_document(options):
        made.append(options)
        return b"%PDF-"
    monkeypatch.setattr(me, "pdf_document", pdf_document)
    at = equations_page()
    at.button(key="make_pdf").click().run()
    assert not at.exception
    assert made == [me.Options()]
    labels = [button.proto.label for button in at.get("download_button")]
    assert labels == ["Equations as LaTeX", "Download the PDF", "Setup as JSON", "Julia script"]
    # Another setup has no PDF yet
    choose(at, "east", "outflow")
    assert at.button(key="make_pdf")
    assert len(at.get("download_button")) == 3


class Installing:
    """A stand-in for the task that installs matplotlib in the browser."""

    def __init__(self, finished=False, failure=None):
        self.finished, self.failure = finished, failure

    def done(self):
        return self.finished

    def exception(self):
        return self.failure


def on_the_site(monkeypatch, *tasks):
    """The page as the site has it, without matplotlib, whose installs take the tasks
    given in turn: what is left of them, and whether matplotlib is in, which a test sets."""
    installed = [False]
    left = list(tasks)
    monkeypatch.setattr(me, "matplotlib_installed", lambda: installed[0])
    monkeypatch.setattr(me, "install_matplotlib", lambda: left.pop(0))
    monkeypatch.setattr(me, "pdf_document", lambda options: b"%PDF-")
    return left, installed


def test_the_site_installs_matplotlib_when_a_pdf_is_asked_for(monkeypatch):
    task = Installing()
    left, installed = on_the_site(monkeypatch, task)
    at = equations_page()
    assert left == [task]
    at.button(key="make_pdf").click().run()
    assert not at.exception
    assert left == []
    assert at.button(key="installing_matplotlib").disabled
    assert "Download the PDF" not in [b.proto.label for b in at.get("download_button")]
    # Looking again, as the page does each second, starts no other install
    at.run()
    assert not at.exception
    assert at.button(key="installing_matplotlib").disabled
    task.finished, installed[0] = True, True
    at.run()
    assert not at.exception
    labels = [button.proto.label for button in at.get("download_button")]
    assert labels == ["Equations as LaTeX", "Download the PDF", "Setup as JSON", "Julia script"]


@pytest.mark.parametrize("failure, expected", [
    (OSError("no network"), "matplotlib, which makes the PDF, did not install: no network. "
                            "Loading the page again tries again."),
    (None, "matplotlib, which makes the PDF, did not install. Loading the page again tries "
           "again."),
])
def test_the_site_says_when_matplotlib_does_not_install(monkeypatch, failure, expected):
    on_the_site(monkeypatch, Installing(finished=True, failure=failure))
    at = equations_page()
    at.button(key="make_pdf").click().run()
    assert not at.exception
    assert [error.value for error in at.error] == [expected]
    assert "Download the PDF" not in [b.proto.label for b in at.get("download_button")]


def test_a_link_opens_the_page_at_its_setup():
    at = equations_page(west="inflow", east="outflow", north="no_slip")
    assert not at.exception
    assert at.sidebar.selectbox(key="option_west").value == "inflow"
    assert equations(at) == expected_equations(me.Options(west="inflow", east="outflow",
                                                          north="no_slip"))


def test_the_address_and_the_share_link_follow_the_sidebar():
    at = equations_page()
    assert not at.query_params
    choose(at, "east", "outflow")
    assert dict(at.query_params) == {"east": "outflow"}
    assert at.main.code[0].value.endswith("?east=outflow")
    choose(at, "east", "no_slip")
    assert not at.query_params


def test_reset_brings_back_the_defaults():
    at = equations_page()
    assert at.sidebar.button(key="reset_setup").disabled
    choose(at, "east", "outflow")
    at.sidebar.toggle(key="option_ramp").set_value(True).run()
    assert not at.sidebar.button(key="reset_setup").disabled
    at.sidebar.button(key="reset_setup").click().run()
    assert not at.exception
    assert equations(at) == expected_equations(me.Options())
    assert not at.query_params
    assert at.sidebar.button(key="reset_setup").disabled


@pytest.mark.parametrize("name", list(me.EXAMPLES))
def test_an_example_sets_up_the_sidebar(name):
    at = equations_page()
    at.sidebar.selectbox(key="example").select(name).run()
    assert not at.exception
    options = me.EXAMPLES[name]
    assert equations(at) == expected_equations(options)
    assert at.sidebar.selectbox(key="option_problem").value == options.problem
    # A problem of the package sets its sides, which the sidebar leaves out
    for side in me.SIDES if options.problem == "cavity" else ():
        assert at.sidebar.selectbox(key=f"option_{side}").value == options.condition(side)
    # The menu clears, so it names no setup the visitor goes on to change
    assert at.sidebar.selectbox(key="example").value is None


def test_a_bug_report_from_the_page_names_its_setup_and_no_other_page_keeps_it():
    at = choose(equations_page(), "east", "outflow")
    assert "- Page: Model equations" in report_lines(at)
    assert any(line.startswith("- Setup: ") and line.endswith("?east=outflow")
               for line in report_lines(at))
    at.switch_page("getting_started_page.py").run()
    assert "- Page: Getting started" in report_lines(at)
    assert not any(line.startswith("- Setup") for line in report_lines(at))


# ── running a simulation ─────────────────────────────────────────────────────

def run_page(at=None):
    return (at or start()).switch_page("run_page.py").run()


def some_fields(x=np.linspace(0, 1, 9), y=None, scalars=(), solid=None, sampled=False):
    """Fields on cells with edges x and y: a vortex about the middle of the unit square,
    (u, v) = (y - 1/2, 1/2 - x), a pressure x + 2y, and each scalar named, x y."""
    y = x if y is None else y
    xc, yc = np.meshgrid((x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2, indexing="ij")
    solid = np.zeros(xc.shape, dtype=bool) if solid is None else solid
    return live_run.Fields(x, y, yc - 0.5, 0.5 - xc, xc + 2 * yc, solid, sampled,
                           {name: xc * yc for name in scalars})


def a_history(steps=1234, tol=1e-6, start=0.3) -> live_run.History:
    """A history whose residual falls tenfold every 200 steps, from start after step 2."""
    found = np.arange(2, steps + 1)
    return live_run.History(found, start * 10.0 ** (-(found - 2) / 200), tol)


def some_walls(stress=True) -> live_run.Walls:
    """The sides of the unit square, 8 cells along each: a scalar T coming in through the
    west side and going out through the east, 1 on average, which the south and north
    sides keep in; and, unless left out, the shear stress on each wall, at the 7 nodes
    between the cells beside it, pushed along by a flow that turns clockwise."""
    centres, nodes = np.arange(1, 16, 2) / 16, np.arange(1, 8) / 8
    warm, push = 1.5 - centres, np.sin(np.pi * nodes) / 10
    gradients = {"T": [live_run.Side("south", centres, np.zeros(8), 0.0),
                       live_run.Side("east", centres, -warm, -1.0),
                       live_run.Side("north", centres, np.zeros(8), 0.0),
                       live_run.Side("west", centres, warm, 1.0)]}
    if not stress:
        return live_run.Walls(gradients, None, "dgsem")
    return live_run.Walls(gradients, [live_run.Side(side, nodes, sign * push) for side, sign in
                                      (("south", -1), ("east", -1), ("north", 1), ("west", 1))])


def a_run(cavity=100.0, fields=None, history=None, walls=None) -> live_run.Result:
    """A run as Julia gives it back, here with the profiles of the gallery's cavity,
    some_fields() and a_history() unless given others, and the walls given, if any."""
    found = va.cavity_profiles(100)
    return live_run.Result(1234, 12.5, 9.9e-7, 3.2e-15, 0.84, "steps: 1234\n", cavity,
                           found.y, found.u, found.x, found.v,
                           some_fields() if fields is None else fields,
                           a_history() if history is None else history, walls)


def layer_data(chart) -> list[pd.DataFrame]:
    """The data of each layer of a chart, which Streamlit sends apart from its spec."""
    import pyarrow as pa
    return [pa.ipc.open_stream(data.data.data).read_pandas() for data in chart.proto.datasets]


MAPS = ("The speed", "The pressure", "The scalar")


def maps_of(at) -> tuple[list[str], list[pd.DataFrame]]:
    """The captions and the tables of the maps of a run, which come last."""
    captions = [caption.value for caption in at.main.caption if caption.value.startswith(MAPS)]
    return captions, [table.value for table in at.main.dataframe][-len(captions):]


def charts_titled(at, *titles: str) -> list:
    """The charts whose titles begin with one of these."""
    return [chart for chart in at.main.get("vega_lite_chart")
            if json.loads(chart.proto.spec).get("title", "").startswith(titles)]


def a_benchmark() -> live_run.Benchmark:
    """A benchmark as Julia gives it back: the heated cavity's at Ra = 10³ on the gallery's
    coarsest grid, with the gallery's quantities."""
    table = va.read("heated_cavity.csv")
    return live_run.Benchmark({quantity: va.value(table, Ra=1e3, solution="MAC2 N=32",
                                                  quantity=quantity)
                               for quantity in va.HEATED_QUANTITIES}, 2.5, "psi_mid = 1.18\n")


def a_study() -> live_run.Study:
    """A study as Julia gives it back: MAC2's against the default manufactured solution."""
    return live_run.Study([8, 16, 32], [0.1359632741, 0.03485475787, 0.008855525699],
                          [0.93, 0.227235393, 0.0526081918], 4.2, "n: (8, 16, 32)\n")


@pytest.fixture
def julia(monkeypatch):
    """Julia as the run page sees it, without starting it: the scripts it ran, runs,
    studies and benchmarks alike, each of which gives back runs.pop(0), or a_run(),
    a_study() or a_benchmark() unless a test puts others there."""
    ran, runs = [], []

    def answer(made):
        def call(script):
            ran.append(script)
            found = runs.pop(0) if runs else made()
            if isinstance(found, Exception):
                raise found
            return found
        return call

    monkeypatch.setattr(live_run, "available", lambda: True)
    monkeypatch.setattr(live_run, "run", answer(a_run))
    monkeypatch.setattr(live_run, "study", answer(a_study))
    monkeypatch.setattr(live_run, "benchmark", answer(a_benchmark))
    return ran, runs


def test_without_juliacall_the_run_page_says_how_to_install_it(monkeypatch):
    monkeypatch.setattr(live_run, "available", lambda: False)
    at = run_page()
    assert not at.exception
    assert at.title[0].value == "Run a simulation"
    assert live_run.INSTALL in at.info[0].value
    assert not at.main.button


def test_the_run_page_runs_the_script_of_the_setup_and_shows_its_run(julia):
    ran, _ = julia
    at = run_page()
    assert not at.exception
    script = js.script(me.Options(), cells=16)
    assert at.text_area[0].value == script
    at.main.button[0].click().run()
    assert not at.exception
    assert ran == [script]
    assert {metric.label: metric.value for metric in at.metric} == {
        "Steps": "1234", "Time reached": "12.5", "Residual": "9.90e-07",
        "Largest |div u|": "3.2e-15", "Wall time": "0.84 s"}
    # The history, the profiles, and two maps
    assert len(at.main.get("vega_lite_chart")) == 5
    captions = [caption.value for caption in at.main.caption]
    source = va.cavity_profiles(100).source
    # Closed by the walls' values
    points = len(va.cavity_profiles(100).y) + 2
    assert sum(caption.endswith(f"through {points} points, and the 17 points of {source}.")
               for caption in captions) == 2
    assert any(caption.startswith("The cavity of the **Lid-driven cavity** page at Re = 100")
               for caption in captions)
    assert at.code[0].value == "steps: 1234"


def test_a_run_shows_its_speed_and_its_pressure_as_maps(julia):
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    assert len(charts_titled(at, *MAPS)) == 2
    assert any(text.value == "**Its fields at t = 12.5**" for text in at.markdown)
    captions, (speed, pressure) = maps_of(at)
    assert captions == [
        "The speed |u| on the run's 8 × 8 cells: up to 0.619, at (0.06, 0.06). Arrows of "
        "equal length point along the velocity, on 64 blocks.",
        "The pressure p less its mean, as only its differences drive the flow, on the run's "
        "8 × 8 cells: from -1.31, at (0.06, 0.06), to 1.31, at (0.94, 0.94)."]
    fields = some_fields()
    assert len(speed) == len(pressure) == 64
    assert np.allclose(speed["|u|"], np.hypot(fields.u, fields.v).ravel())
    assert np.allclose(speed["u"], fields.u.ravel()) and np.allclose(speed["v"], fields.v.ravel())
    assert np.allclose(pressure["p"], fields.p.ravel() - 1.5)


def test_the_arrows_point_along_the_velocity(julia):
    at = run_page()
    at.main.button[0].click().run()
    [speed] = charts_titled(at, "The speed")
    rects, arrows = json.loads(speed.proto.spec)["layer"]
    assert arrows["mark"]["shape"] == "arrow"
    pointing = layer_data(speed)[1]
    assert len(pointing) == 64
    # The symbol points up the page at no angle, and turns clockwise by its angle. The vortex,
    # (y - 1/2, 1/2 - x), turns clockwise too: up and to the east in the north-west corner,
    # down and to the east in the north-east, and so on
    corners = pointing.set_index(["x", "y"])["angle"]
    assert corners[0.0625, 0.9375] == pytest.approx(45)
    assert corners[0.9375, 0.9375] == pytest.approx(135)
    assert corners[0.9375, 0.0625] == pytest.approx(225)
    assert corners[0.0625, 0.0625] == pytest.approx(315)


def test_a_run_with_a_scalar_maps_it_too(julia):
    _, runs = julia
    runs.append(a_run(fields=some_fields(scalars=("c", "T"))))
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    assert len(charts_titled(at, *MAPS)) == 4
    captions, tables = maps_of(at)
    assert captions[2:] == [
        f"The scalar {name} on the run's 8 × 8 cells: from 0.00391, at (0.06, 0.06), to "
        "0.879, at (0.94, 0.94)." for name in ("c", "T")]
    assert [list(table.columns) for table in tables[2:]] == [["x", "y", "c"], ["x", "y", "T"]]


def test_a_scalar_the_same_throughout_says_so(julia):
    _, runs = julia
    fields = some_fields(scalars=("c",))
    fields.scalars["c"] = np.zeros_like(fields.u)
    runs.append(a_run(fields=fields))
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    assert maps_of(at)[0][2] == "The scalar c on the run's 8 × 8 cells: 0 throughout."


def test_a_finer_run_is_averaged_over_blocks_of_its_cells_by_their_areas(julia):
    _, runs = julia
    # Cells that widen along x, 128 of them, and 4 along y
    x = np.linspace(0, 1, 129) ** 2
    runs.append(a_run(fields=some_fields(x, np.linspace(0, 0.5, 5), scalars=("c",))))
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    captions, (speed, pressure, scalar) = maps_of(at)
    assert captions[0].startswith("The speed |u| on the run's 128 × 4 cells, averaged over "
                                  "blocks of 2 × 1 of them:")
    assert len(speed) == len(pressure) == len(scalar) == 64 * 4
    # c = x y: a block's mean over its two cells, by their widths, is y times the mean of x
    widths = np.diff(x)
    centres = (x[1:] + x[:-1]) / 2
    means = (centres * widths).reshape(64, 2).sum(axis=1) / widths.reshape(64, 2).sum(axis=1)
    ys = np.array([0.0625, 0.1875, 0.3125, 0.4375])
    assert np.allclose(scalar["c"], np.outer(means, ys).ravel())


def test_solid_cells_are_left_out_of_the_maps(julia):
    _, runs = julia
    solid = np.zeros((8, 8), dtype=bool)
    solid[:4, :2] = True                    # a step in the south-west corner
    runs.append(a_run(fields=some_fields(solid=solid)))
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    captions, (speed, pressure) = maps_of(at)
    assert all(caption.endswith(". Blank where the cells are solid.") for caption in captions)
    assert len(speed) == len(pressure) == 64 - 8
    assert not ((speed["x"] < 0.5) & (speed["y"] < 0.25)).any()
    # The pressure's mean, over the fluid alone
    assert np.isclose(pressure["p"].mean(), 0)


def test_a_dgsem_run_s_maps_say_where_their_values_come_from(julia):
    _, runs = julia
    runs.append(a_run(fields=some_fields(np.linspace(0, 1, 17), sampled=True)))
    at = run_page()
    at.main.button[0].click().run()
    assert maps_of(at)[0][0].startswith(
        "The speed |u| at the centres of 16 × 16 equal cells, from the DGSEM's polynomials:")


def test_a_wider_domain_keeps_its_shape_on_its_maps(julia):
    _, runs = julia
    runs.append(a_run(fields=some_fields(np.linspace(0, 4, 33), np.linspace(0, 1, 9))))
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    for chart in charts_titled(at, *MAPS):
        spec = json.loads(chart.proto.spec)
        assert (spec["width"], spec["height"]) == (320, 80)
        assert spec["autosize"] == {"type": "pad"}
    captions, _ = maps_of(at)
    # 16 arrows along x, and 4 along y
    assert captions[0].endswith("on 64 blocks.")


def test_a_run_whose_state_the_app_does_not_read_has_no_maps(julia):
    _, runs = julia
    run = a_run()
    run.fields = None
    runs.append(run)
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    assert not charts_titled(at, *MAPS)
    assert not any(text.value.startswith("**Its fields") for text in at.markdown)


def history_of(at) -> tuple[str, list[pd.DataFrame]]:
    """The caption of a run's history, and the data of each layer of its chart."""
    [chart] = charts_titled(at, "The residual")
    [caption] = [caption.value for caption in at.main.caption
                 if caption.value.startswith("The residual")]
    return caption, layer_data(chart)


def test_a_run_charts_its_residual_against_its_steps(julia):
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    caption, (line, tolerance) = history_of(at)
    assert caption == ("The residual max |Δu| / Δt after each step, from step 2 to step 1234, "
                       "on a logarithmic scale: from 0.3 to 2.1e-07. It falls below the "
                       "tolerance, 1e-06, the dashed line, after step 1098.")
    found = a_history()
    assert line["Step"].tolist() == found.steps.tolist()
    assert np.allclose(line["Residual"], found.residuals)
    assert tolerance["Residual"].tolist() == [1e-6]
    [chart] = charts_titled(at, "The residual")
    assert json.loads(chart.proto.spec)["layer"][0]["encoding"]["y"]["scale"] == {"type": "log"}


def test_a_long_history_is_charted_at_steps_taken_evenly(julia):
    _, runs = julia
    runs.append(a_run(history=a_history(10001)))
    at = run_page()
    at.main.button[0].click().run()
    caption, (line, _) = history_of(at)
    assert ", at 2000 of its 10000 steps, taken evenly." in caption
    assert len(line) == 2000
    assert (line["Step"].iloc[0], line["Step"].iloc[-1]) == (2, 10001)
    assert np.allclose(np.diff(line["Step"]), 5, atol=1)


def test_a_run_up_to_a_time_has_no_tolerance(julia):
    _, runs = julia
    runs.append(a_run(history=a_history(tol=None)))
    at = run_page()
    at.main.button[0].click().run()
    caption, layers = history_of(at)
    assert len(layers) == 1
    assert caption.endswith("from 0.3 to 2.1e-07.")


def test_a_run_that_never_reaches_its_tolerance_says_so(julia):
    _, runs = julia
    runs.append(a_run(history=a_history(start=10.0)))
    at = run_page()
    at.main.button[0].click().run()
    caption, _ = history_of(at)
    assert caption.endswith("It stays above the tolerance, 1e-06, the dashed line.")


def test_a_history_at_rest_has_no_chart(julia):
    _, runs = julia
    still = a_history()
    still.residuals[:] = 0
    runs.append(a_run(history=still))
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    assert not charts_titled(at, "The residual")


def test_a_run_without_a_history_has_no_chart_of_it(julia):
    _, runs = julia
    run = a_run()
    run.history = None
    runs.append(run)
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    assert not charts_titled(at, "The residual")
    assert len(at.main.get("vega_lite_chart")) == 4


WALLS = ("∂", "The shear stress")


def walls_of(at) -> tuple[list[str], list[pd.DataFrame]]:
    """The captions and the tables of a run's charts along its sides, which come last."""
    captions = [caption.value for caption in at.main.caption if caption.value.startswith(WALLS)]
    return captions, [table.value for table in at.main.dataframe][-len(captions):]


def test_a_run_charts_its_scalars_gradients_and_its_shear_stress_along_its_sides(julia):
    _, runs = julia
    runs.append(a_run(walls=some_walls()))
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    assert any(text.value == "**Along its sides**" for text in at.markdown)
    # Opposite sides share a chart, in the order south, north, west, east
    assert [json.loads(chart.proto.spec)["title"] for chart in charts_titled(at, *WALLS)] == [
        "∂T/∂n along the south and north sides", "∂T/∂n along the west and east sides",
        "The shear stress on the south and north walls",
        "The shear stress on the west and east walls"]
    captions, tables = walls_of(at)
    assert captions == [
        "∂T/∂n, the derivative of T along the outward normal of the south and north sides: "
        "along the south side 0 throughout; along the north side 0 throughout.",
        "∂T/∂n, the derivative of T along the outward normal of the west and east sides: "
        "along the west side from 0.562 to 1.44, 1 on average; along the east side from -1.44 "
        "to -0.562, -1 on average.",
        "The shear stress the fluid exerts on the south and north walls, positive along x, at "
        "the nodes between the cells beside them: on the south wall from -0.1 to -0.0383; on "
        "the north wall from 0.0383 to 0.1.",
        "The shear stress the fluid exerts on the west and east walls, positive along y, at "
        "the nodes between the cells beside them: on the west wall from 0.0383 to 0.1; on the "
        "east wall from -0.1 to -0.0383."]
    assert any(caption.value.startswith("Where T takes values a unit apart on two walls a unit "
                                        "apart, as the temperature does in the package's "
                                        "heated cavities, ∂T/∂n is the local Nusselt number")
               for caption in at.main.caption)
    walls = some_walls()
    along_x, along_y = tables[0], tables[1]
    assert list(along_x.columns) == ["Side", "x", "∂T/∂n"]
    assert list(along_y.columns) == ["Side", "y", "∂T/∂n"]
    assert along_y["Side"].tolist() == ["west"] * 8 + ["east"] * 8
    assert np.allclose(along_y["∂T/∂n"], np.concatenate([walls.gradients["T"][3].values,
                                                         walls.gradients["T"][1].values]))
    assert list(tables[2].columns) == ["Side", "x", "shear stress"]
    assert len(tables[2]) == len(tables[3]) == 14


def test_the_sides_along_y_are_charted_up_the_page_the_second_of_a_pair_dashed(julia):
    _, runs = julia
    runs.append(a_run(walls=some_walls()))
    at = run_page()
    at.main.button[0].click().run()
    [along_x, along_y] = [json.loads(chart.proto.spec)["encoding"]
                          for chart in charts_titled(at, "∂T/∂n")]
    assert (along_x["x"]["field"], along_x["y"]["field"]) == ("x", "∂T/∂n")
    assert (along_y["x"]["field"], along_y["y"]["field"]) == ("∂T/∂n", "y")
    assert along_y["order"]["field"] == "y"
    assert along_y["color"]["scale"] == {"domain": ["west", "east"], "range": [TEAL, ORANGE]}
    assert along_y["strokeDash"]["scale"] == {"domain": ["west", "east"],
                                              "range": [[1, 0], [6, 4]]}


def test_a_side_alone_has_a_chart_without_a_legend(julia):
    _, runs = julia
    walls = some_walls()
    walls.gradients = {}
    walls.stress = [walls.stress[2]]            # the north wall, the others open or free
    runs.append(a_run(walls=walls))
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    [chart] = charts_titled(at, *WALLS)
    spec = json.loads(chart.proto.spec)
    assert spec["title"] == "The shear stress on the north wall"
    assert spec["encoding"]["color"]["legend"] is None
    assert spec["encoding"]["color"]["scale"]["range"] == [ORANGE]
    assert walls_of(at)[0] == [
        "The shear stress the fluid exerts on the north wall, positive along x, at the nodes "
        "between the cells beside it: on the north wall from 0.0383 to 0.1."]


def test_a_side_s_values_beside_solid_cells_are_left_out(julia):
    _, runs = julia
    walls = some_walls()
    walls.stress[0].values[:3] = np.nan     # the south wall, beneath a block at its west end
    runs.append(a_run(walls=walls))
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    captions, tables = walls_of(at)
    assert captions[2].endswith("on the south wall from -0.1 to -0.0383; on the north wall "
                                "from 0.0383 to 0.1. Left out beside solid cells.")
    assert not captions[3].endswith("Left out beside solid cells.")
    # The table keeps them, blank; the chart leaves them out
    assert tables[2]["shear stress"].isna().sum() == 3
    [chart, _] = charts_titled(at, "The shear stress")
    assert len(layer_data(chart)[0]) == 14 - 3


@pytest.mark.parametrize("why, said", [
    ("dgsem", "The package's wall_shear_stress takes a MAC grid's run, so a DGSEM's run has no "
              "shear stress on its walls here."),
    ("viscosity", "The package's wall_shear_stress takes a constant viscosity, or a k-ε "
                  "model's, so a fluid whose viscosity varies otherwise has no shear stress on "
                  "its walls here."),
])
def test_a_run_without_a_shear_stress_says_why(julia, why, said):
    _, runs = julia
    walls = some_walls(stress=False)
    walls.why = why
    runs.append(a_run(walls=walls))
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    assert not charts_titled(at, "The shear stress")
    assert len(charts_titled(at, "∂")) == 2
    assert any(caption.value == said for caption in at.main.caption)


def test_a_run_with_nothing_along_its_sides_says_nothing_of_them(julia):
    _, runs = julia
    runs.append(a_run(walls=live_run.Walls({}, [])))
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    assert not any(text.value == "**Along its sides**" for text in at.markdown)
    assert len(at.main.get("vega_lite_chart")) == 5


def test_the_run_page_offers_the_verification_page_s_studies(julia):
    at = run_page()
    assert not at.exception
    space = va.read("mms_space.csv")
    studies = list(dict.fromkeys((row["solution"], row["flow"]) for row in va.rows(space)))
    choice = at.selectbox(key="study_choice")
    assert choice.options == [f"{solution}, the {flow} solution" for solution, flow in studies]
    assert at.code[0].value == js.study_script("MAC2 central", "default", "rk3cn").rstrip()


def test_a_study_s_choices_write_its_script(julia):
    at = run_page()
    at.selectbox(key="study_choice").set_value(("MAC4", "generic")).run()
    at.radio(key="study_scheme").set_value("rk3").run()
    assert not at.exception
    assert at.code[0].value == js.study_script("MAC4", "generic", "rk3").rstrip()


def test_a_study_shows_its_errors_and_orders_beside_the_verification_page_s(julia):
    ran, _ = julia
    at = run_page()
    at.button(key="study_run").click().run()
    assert not at.exception
    assert ran == [js.study_script("MAC2 central", "default", "rk3cn")]
    assert at.subheader[-1].value == "The last study: MAC2 central, the default solution, with RK3CN"
    assert at.metric[0].value == "4.2 s"
    errors, orders = (table.value for table in at.main.dataframe[:2])
    assert errors.to_dict("records") == [
        {"n": 8, "Velocity error": "1.36e-01", "Velocity error, Verification page": "–",
         "Pressure error": "9.30e-01", "Pressure error, Verification page": "–"},
        {"n": 16, "Velocity error": "3.49e-02", "Velocity error, Verification page": "3.49e-02",
         "Pressure error": "2.27e-01", "Pressure error, Verification page": "2.27e-01"},
        {"n": 32, "Velocity error": "8.86e-03", "Velocity error, Verification page": "8.86e-03",
         "Pressure error": "5.26e-02", "Pressure error, Verification page": "5.26e-02"}]
    space = va.read("mms_space.csv")
    ns, eu = va.series(space, "n", "velocity", solution="MAC2 central", flow="default")
    assert orders.to_dict("records")[0] == {
        "Quantity": "Velocity",
        "Orders here, n = 8, 16, 32": va.shown_orders(va.observed([8, 16, 32], a_study().velocity)),
        "Orders on the Verification page, n = 16, 32, 64, 128": va.shown_orders(va.observed(ns, eu)),
        "Formal order": "2"}
    assert orders["Orders here, n = 8, 16, 32"][0] == "1.96, 1.98"
    assert len(charts_titled(at, "The largest velocity error", "The largest pressure error")) == 2
    [caption] = [caption.value for caption in at.main.caption
                 if caption.value.startswith("The largest velocity error")]
    assert caption.endswith("here on n = 8, 16, 32, from 1.36e-01 to 8.86e-03, and on the "
                            "Verification page on n = 16, 32, 64, 128, dashed.")


def test_a_study_julia_stops_shows_julia_s_message(julia):
    _, runs = julia
    runs.append(live_run.RunError("LoadError: oops", "before\n"))
    at = run_page()
    at.button(key="study_run").click().run()
    assert not at.exception
    assert at.error[0].value == "Julia stopped the study:"
    assert [code.value for code in at.code][1:3] == ["LoadError: oops", "before"]


def benchmark_scripts(at) -> list[str]:
    """The scripts of the gallery's benchmarks the page shows."""
    return [code.value for code in at.code if code.value.startswith(
        ("# The differentially heated cavity", "# Gartling's"))]


def test_the_run_page_offers_the_gallery_s_benchmarks(julia):
    at = run_page()
    assert not at.exception
    assert at.selectbox(key="benchmark_choice").options == [
        "The differentially heated cavity", "The backward-facing step at Re = 800"]
    assert at.radio(key="benchmark_cells_heated_cavity").options == ["16", "32"]
    assert at.radio(key="benchmark_ra").options == ["10³", "10⁴", "10⁵", "10⁶"]
    assert benchmark_scripts(at) == [js.benchmark_script("heated_cavity", 16, 1e3).rstrip()]


def test_a_benchmark_s_choices_write_its_script(julia):
    at = run_page()
    at.radio(key="benchmark_cells_heated_cavity").set_value(32).run()
    at.radio(key="benchmark_ra").set_value(1e5).run()
    assert benchmark_scripts(at) == [js.benchmark_script("heated_cavity", 32, 1e5).rstrip()]
    at.selectbox(key="benchmark_choice").set_value("step").run()
    assert not at.exception
    assert "benchmark_ra" not in [radio.key for radio in at.radio]       # the step has no Ra
    assert at.radio(key="benchmark_cells_step").options == ["8", "16"]
    assert benchmark_scripts(at) == [js.benchmark_script("step", 8).rstrip()]


def test_a_heated_cavity_s_benchmark_is_set_beside_the_gallery_and_the_references(julia):
    ran, _ = julia
    at = run_page()
    at.button(key="benchmark_run").click().run()
    assert not at.exception
    assert ran == [js.benchmark_script("heated_cavity", 16, 1e3)]
    assert at.subheader[-1].value == ("The last benchmark: the differentially heated cavity at "
                                      "Ra = 10³, on 16 cells across")
    assert at.metric[-1].value == "2.5 s"
    table = at.main.dataframe[-1].value
    assert list(table.columns) == ["Quantity", "Here, N=16", "Gallery, N=32", "Gallery, N=64",
                                   "Gallery, N=128", "de Vahl Davis (1983)",
                                   "Here less the best reference"]
    rows = table.set_index("Quantity")
    assert rows.loc["Nu, hot wall"].tolist() == [
        "1.11994", "1.11994", va.shown_value(va.value(
            va.read("heated_cavity.csv"), Ra=1e3, solution="MAC2 N=64", quantity="Nu")),
        va.shown_value(va.value(va.read("heated_cavity.csv"), Ra=1e3, solution="MAC2 N=128",
                                quantity="Nu")), "1.118", "+0.17%"]
    # A value set off from the references in percent, its position to four decimals by its
    # difference, and a dash where de Vahl Davis gives none
    assert rows.loc["largest u on x = 0.5", "Here less the best reference"] == "+0.39%"
    where = table.iloc[list(va.HEATED_QUANTITIES).index("u_max_y")]
    assert (where["Here, N=16"], where["Here less the best reference"]) == ("0.8135", "+0.0005")
    assert rows.loc["largest |ψ|", "de Vahl Davis (1983)"] == "–"
    assert rows.loc["largest |ψ|", "Here less the best reference"] == "–"
    assert at.code[-1].value == "psi_mid = 1.18"


def test_a_step_s_benchmark_is_set_beside_the_gallery_and_gartling_s(julia):
    ran, runs = julia
    points = va.read("step_re800_points.csv")
    [coarsest] = va.rows(points, solution="MAC2 N=16")
    names = va.STEP_POINTS | va.STEP_CENTRES
    runs.append(live_run.Benchmark({name: coarsest[name] for name in names}, 41.0, ""))
    at = run_page()
    at.selectbox(key="benchmark_choice").set_value("step").run()
    at.radio(key="benchmark_cells_step").set_value(16).run()
    at.button(key="benchmark_run").click().run()
    assert not at.exception
    assert ran == [js.benchmark_script("step", 16)]
    assert at.subheader[-1].value == ("The last benchmark: the backward-facing step at Re = 800, "
                                      "on 16 cells across")
    table = at.main.dataframe[-1].value
    assert list(table.columns) == ["Quantity", "Here, N=16", "Gallery, N=16", "Gallery, N=32",
                                   "Gallery, N=64", "Gartling (1990)", "Here less Gartling's"]
    assert table["Quantity"].tolist() == list(names.values())
    assert table.iloc[0].tolist() == ["x₁, lower reattachment", "5.2087", "5.2087", "5.9287",
                                      "6.0650", "6.1000", "-0.8913"]
    assert table["Here, N=16"].tolist() == table["Gallery, N=16"].tolist()


def test_a_benchmark_julia_stops_shows_julia_s_message(julia):
    _, runs = julia
    runs.append(live_run.RunError("LoadError: oops", "before\n"))
    at = run_page()
    at.button(key="benchmark_run").click().run()
    assert not at.exception
    assert at.error[0].value == "Julia stopped the benchmark:"
    assert [code.value for code in at.code][-2:] == ["LoadError: oops", "before"]


def test_a_run_of_another_flow_has_no_reference(julia):
    _, runs = julia
    runs.append(a_run(cavity=None))
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    assert len(at.main.get("vega_lite_chart")) == 5
    captions = [caption.value for caption in at.main.caption]
    points = len(va.cavity_profiles(100).y)
    assert sum(caption.endswith(f"a line through {points} points.") for caption in captions) == 2
    assert not any("Lid-driven cavity" in caption for caption in captions)


def test_the_cavity_at_re_1000_is_set_against_its_reference(julia):
    _, runs = julia
    runs.append(a_run(cavity=1000.0))
    at = run_page()
    at.main.button[0].click().run()
    source = va.cavity_profiles(1000).source
    captions = [caption.value for caption in at.main.caption]
    assert sum(caption.endswith(f"points of {source}.") for caption in captions) == 2


def test_a_run_julia_stops_shows_julia_s_message(julia):
    _, runs = julia
    runs.append(live_run.RunError("LoadError: UndefVarError: `x` not defined", "before\n"))
    at = run_page()
    at.main.button[0].click().run()
    assert not at.exception
    assert at.error[0].value == "Julia stopped the run:"
    assert [code.value for code in at.code][:2] == ["LoadError: UndefVarError: `x` not defined",
                                                "before"]
    assert not at.metric


def test_a_run_juliacall_could_not_start_shows_why(julia):
    _, runs = julia
    runs.append(RuntimeError("could not install Julia"))
    at = run_page()
    at.main.button[0].click().run()
    assert at.exception[0].message == "could not install Julia"
    assert not at.metric


def test_the_cells_and_the_time_write_the_script_again(julia):
    at = run_page()
    at.select_slider(key="run_cells").set_value(32).run()
    assert at.text_area[0].value == js.script(me.Options(), cells=32)
    at.radio(key="run_until").set_value("Up to a time").run()
    at.number_input(key="run_tend").set_value(2.5).run()
    assert not at.exception
    assert at.text_area[0].value == js.script(me.Options(), cells=32, tend=2.5)


def test_the_script_as_changed_is_the_one_that_runs(julia):
    ran, _ = julia
    at = run_page()
    mine = "using IncompressibleCFD\ns = simulate(LidDrivenCavity(Re = 10.0), MAC2(8))\n"
    at.text_area[0].input(mine).run()
    at.main.button[0].click().run()
    assert ran == [mine]
    assert not any(caption.value.startswith("Of a script other")
                   for caption in at.main.caption)
    # The last run stays, said to be of another script, once the script changes
    at.select_slider(key="run_cells").set_value(8).run()
    assert at.metric
    assert any(caption.value.startswith("Of a script other") for caption in at.main.caption)


def test_the_run_page_takes_the_setup_of_the_model_equations_page(julia):
    at = choose(equations_page(), "east", "outflow")
    at = run_page(at)
    assert not at.exception
    options = me.normalise(me.Options(east="outflow"))
    assert at.text_area[0].value == js.script(options, cells=16)
    assert "- Page: Run a simulation" in report_lines(at)
    assert any(line.startswith("- Setup: ") and line.endswith("?east=outflow")
               for line in report_lines(at))


def test_the_run_page_takes_a_setup_from_its_address(julia):
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60)
    at.query_params["east"] = "outflow"
    at = at.run().switch_page("run_page.py").run()
    assert at.text_area[0].value == js.script(me.Options(east="outflow"), cells=16)


def test_the_navigation_puts_the_run_page_with_the_package():
    source = (APP / "streamlit_app.py").read_text()
    assert source.index('"verification_page.py"') < source.index('"run_page.py"')
    assert source.index('"run_page.py"') < source.index('"Validation gallery"')
    assert run_page().title[0].value == "Run a simulation"


def test_in_the_browser_the_app_leaves_the_run_page_out(monkeypatch):
    monkeypatch.setattr(sys, "platform", "emscripten")
    at = start()
    assert not at.exception
    at.switch_page("api_page.py")
    with pytest.raises(ValueError, match="Could not find a navigation page"):
        at.switch_page("run_page.py")
