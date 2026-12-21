"""The app's pages, driven by Streamlit's testing API.

They need the app's requirements, requirements.txt, so these tests skip themselves
without them.
"""

import re
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import api
import julia_script as js
import model_equations as me
import validation as va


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


# ── verification ─────────────────────────────────────────────────────────────

def verification_page():
    return start().switch_page("verification_page.py").run()


def test_the_verification_page_shows_the_orders_in_space_and_time():
    at = verification_page()
    assert not at.exception
    assert at.title[0].value == "Verification"
    assert [header.value for header in at.main.header] == [
        "In space", "In time", "Flows with exact solutions"]
    # Velocity and pressure in space, and the time schemes on three discretizations
    assert len(at.main.get("vega_lite_chart")) == 2 + 3
    assert [tab.label for tab in at.main.tabs] == list(
        dict.fromkeys(va.read("exact_solutions.csv").column("solution")))
    captions = [caption.value for caption in at.main.caption]
    assert sum(caption.startswith("Worked out beforehand by") for caption in captions) == 3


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
    assert options_shown(at) == {"south", "east", "north", "west", "ramp", "viscosity", "density",
                                 "scalar", "discretization", "convection", "time_scheme", "x_spacing",
                                 "y_spacing"}
    choose(at, "north", "free_slip")
    assert options_shown(at) == {"south", "east", "north", "west", "viscosity", "density",
                                 "scalar", "discretization", "convection", "time_scheme", "x_spacing",
                                 "y_spacing"}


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


@pytest.mark.parametrize("model", ["prescribed", "power_law", "bingham", "carreau"])
def test_each_viscosity_model_renders_its_equations(model):
    at = choose(equations_page(), "viscosity", model)
    assert not at.exception
    assert equations(at) == expected_equations(me.Options(viscosity=model))
    assert at.query_params["viscosity"] == model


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
    for side in me.SIDES:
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
