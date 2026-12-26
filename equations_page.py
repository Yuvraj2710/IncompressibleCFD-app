"""The model equations page: pick a flow setup in the sidebar and read its equations.

The content comes from model_equations, which the tests check without Streamlit. The
PDF takes matplotlib, which takes a while to install and load in the browser: the site
leaves it out, and the page installs it, and builds the PDF, only when the visitor asks
for one. A download button cannot build its file when clicked on the site, where stlite
has no server to fetch it from: one button builds the PDF, and a second downloads it.
"""

from dataclasses import asdict
from urllib.parse import urlencode

import streamlit as st

import api
import julia_script as js
import model_equations as me

# The sidebar under its headings. The choices for an option depend only on those above it.
SIDEBAR = (
    ("Problem", ("problem", "inlet", "periodic", "ends", "two_fluids", "interface")),
    ("Boundary conditions", ("south", "east", "north", "west")),
    ("Lid", ("ramp",)),
    ("Scalar", ("scalar", "scalar_south", "scalar_east", "scalar_north", "scalar_west",
                "source", "initial", "buoyancy")),
    ("Second scalar", ("second_scalar", "second_scalar_south", "second_scalar_east",
                       "second_scalar_north", "second_scalar_west", "second_scalar_buoyancy")),
    ("Fluid", ("viscosity", "density")),
    ("Discretization", ("discretization", "convection", "time_scheme")),
    ("Grid", ("x_spacing", "y_spacing")),
)
LABELS = {
    "problem": "Problem",
    "inlet": "Inlet channel ahead of the step",
    "periodic": "Periodic sides",
    "ends": "Floor and ceiling",
    "two_fluids": "Two fluids of their own density and viscosity",
    "interface": "Interface",
    "south": "South side, y = 0",
    "east": "East side, x = Lx",
    "north": "North side, y = Ly",
    "west": "West side, x = 0",
    "ramp": "Speed the lid up from rest",
    "viscosity": "Viscosity",
    "density": "Density",
    "discretization": "Discretization",
    "convection": "Convection",
    "time_scheme": "Time scheme",
    "x_spacing": "Cells along x",
    "y_spacing": "Cells along y",
    "scalar": "Carry a scalar",
    "scalar_south": "Scalar on the south side",
    "scalar_east": "Scalar on the east side",
    "scalar_north": "Scalar on the north side",
    "scalar_west": "Scalar on the west side",
    "source": "Source of the scalar",
    "initial": "Initial value of the scalar",
    "buoyancy": "Buoyancy of the scalar",
    "second_scalar": "Carry a second scalar, T",
    "second_scalar_south": "T on the south side",
    "second_scalar_east": "T on the east side",
    "second_scalar_north": "T on the north side",
    "second_scalar_west": "T on the west side",
    "second_scalar_buoyancy": "Buoyancy of T",
}
HELP = {
    "problem": "The cavity, whose sides, scalars and fluid you pick, or one of the package's own "
               "problems, whose type sets all of them but the discretization, which is yours to "
               "pick, and the turbulent channel's turbulence model, which you pick too. The "
               "static drop, the capillary wave, the rising bubble, the Rayleigh–Taylor "
               "instability and the dam break are two immiscible fluids, told apart by a phase "
               "field, a volume fraction or a conservative level set.",
    "inlet": "An inlet channel ahead of the step, its floor a solid block, as Erturk (2008) has "
             "it, rather than the inflow at the step, as Gartling (1990) has it.",
    "periodic": "Rayleigh–Bénard convection in a layer periodic along x, rather than a box "
                "with insulated walls on its east and west sides; the static drop in a box "
                "periodic along x and y, rather than one of no-slip walls.",
    "two_fluids": "A drop ten times as dense and as viscous as the fluid around it, as "
                  "TwoFluids gives them, rather than of the same density and viscosity.",
    "interface": "How the two fluids are told apart: by a phase field, whose diffuse interface "
                 "the Cahn–Hilliard equation carries; by a volume fraction, whose sharp "
                 "interface MAC2 reconstructs in each cell and moves geometrically; or by a "
                 "conservative level set, a volume fraction smoothed across the interface, "
                 "which a reinitialization keeps a cell or so wide. The last two take uniform "
                 "square cells.",
    "ends": "Insulated floor and ceiling, as de Vahl Davis (1983) has them, or conducting ones, "
            "at a temperature linear between the hot wall and the cold one, as nearly as "
            "Betts & Bokhari's (2000) partially conducting ones are.",
    "north": "A moving north wall is the cavity's lid. Periodic sides come in opposite pairs: "
             "the north side is periodic when the south side is, and only then.",
    "west": "Periodic sides come in opposite pairs: the west side is periodic when the east "
            "side is, and only then.",
    "ramp": "Speed the lid up smoothly over the time tramp, rather than start it at full speed.",
    "viscosity": "A constant viscosity, or one that varies: prescribed in space and time, or "
                 "with the strain rate, as in a power-law fluid, a Bingham plastic or a Carreau "
                 "fluid; or, in a flow without a scalar, a model of turbulence, whose eddy "
                 "viscosity joins the fluid's: the k-ε model with wall functions, or a model that "
                 "resolves the viscous sublayer: Launder & Sharma's or Chien's low-Reynolds-number "
                 "k-ε model, Wilcox's k-ω, Menter's SST or Spalart–Allmaras. A model that "
                 "resolves the viscous sublayer makes the differentially heated cavity Betts & "
                 "Bokhari's turbulent tall cavity.",
    "density": "A constant density, or one that varies: prescribed in space and time, or a "
               "function of the scalar, which carries it. The density stays constant where "
               "the scalar's buoyancy pushes the flow, as the Boussinesq approximation has it, "
               "and in a turbulent flow.",
    "discretization": "How the package discretizes the equations in space. MAC4 and the "
                      "DGSEM take fewer setups than MAC2: the page says when one is beyond "
                      "them.",
    "convection": "How MAC2 takes the values of the convected velocity, and scalar, on "
                  "the faces of the cells. MAC4 convects by central differences and the "
                  "DGSEM with an upwind flux.",
    "time_scheme": "How the package steps the equations in time. `simulate` takes AB2 "
                   "unless told otherwise; the page and its script take RK3CN, as the "
                   "package's README does.",
    "x_spacing": "How MAC2 lays out its cells along x: uniform, or stretched to resolve a thin "
                 "layer with fewer cells. The equations do not change; the page adds the map "
                 "of the faces.",
    "y_spacing": "How MAC2 lays out its cells along y: uniform, or stretched to resolve a thin "
                 "layer with fewer cells.",
    "scalar": "A passive scalar, such as a temperature or a concentration, that the flow "
              "carries and that diffuses.",
    "scalar_south": "The scalar is periodic on a side where the flow is, and only there.",
    "source": "A source s(x, y, t) of the scalar, rather than none.",
    "initial": "An initial value c₀(x, y) of the scalar, rather than zero.",
    "buoyancy": "Let the scalar push the flow by its buoyancy, as a temperature does in "
                "natural convection (the Boussinesq approximation), rather than ride on it.",
    "second_scalar": "A second scalar T beside the first, c, such as a temperature beside a "
                     "concentration, with conditions, a diffusivity and a buoyancy of its own.",
    "second_scalar_south": "T is periodic on a side where the flow is, and only there.",
    "second_scalar_buoyancy": "Let T push the flow by its buoyancy too, rather than ride on it. "
                              "Where both scalars push it, their forces add up.",
}


def _remember(name: str) -> None:
    """Keep the visitor's choice, so that it comes back when a choice that rules it out goes."""
    st.session_state["setup"][name] = st.session_state[f"option_{name}"]


def _option(name: str, allowed: dict):
    key = f"option_{name}"
    wanted = st.session_state["setup"].get(name, getattr(me.Options(), name))
    st.session_state[key] = wanted if wanted in allowed else next(iter(allowed))
    common = dict(key=key, help=HELP.get(name), on_change=_remember, args=(name,))
    if allowed is me.BOOLEAN:
        return st.sidebar.toggle(LABELS[name], **common)
    return st.sidebar.selectbox(LABELS[name], list(allowed), format_func=allowed.get,
                                disabled=len(allowed) == 1, **common)


def _load_example() -> None:
    """Start from the example picked, and clear the pick: the menu names no setup the
    visitor has since changed."""
    st.session_state["setup"] = asdict(me.EXAMPLES[st.session_state["example"]])
    st.session_state["example"] = None
    st.session_state.pop("file_error", None)


def _open_file(key: str) -> None:
    """Start from the setup a file names, or say what is wrong with it. A new key for the
    uploader then clears it: it names no setup the visitor has since changed."""
    upload = st.session_state[key]
    if upload is None:
        return
    try:
        st.session_state["setup"] = asdict(me.from_config(upload.getvalue()))
        st.session_state.pop("file_error", None)
    except ValueError as error:
        st.session_state["file_error"] = f"{upload.name}: {error}"
    st.session_state["uploads"] = st.session_state.get("uploads", 0) + 1


def _reset() -> None:
    st.session_state["setup"] = {}
    st.session_state.pop("file_error", None)


def start_from() -> None:
    """The top of the sidebar: an example to start from, and a way back to the defaults."""
    st.sidebar.selectbox("Start from an example", list(me.EXAMPLES), index=None,
                         placeholder="Pick an example setup", key="example",
                         on_change=_load_example)
    key = f"setup_file_{st.session_state.get('uploads', 0)}"
    st.sidebar.file_uploader("Open a setup file", type="json", key=key,
                             on_change=_open_file, args=(key,),
                             help="A setup saved from this page with \"Setup as JSON\".")
    if "file_error" in st.session_state:
        st.sidebar.error(st.session_state["file_error"], icon=":material/error:")
    current = me.normalise(me.Options(**st.session_state["setup"]))
    st.sidebar.button("Reset to defaults", icon=":material/restart_alt:", key="reset_setup",
                      on_click=_reset, disabled=current == me.Options(), width="stretch")


def setup() -> me.Options:
    """The setup the sidebar picks, with an option shown only where it applies. A visit
    starts at the setup its address names, and the address follows the sidebar."""
    if "setup" not in st.session_state:
        st.session_state["setup"] = me.from_query(st.query_params.to_dict())
    start_from()
    defaults = me.Options()
    values: dict = {}
    for heading, names in SIDEBAR:
        shown = False
        for name in names:
            allowed = me.choices(name, me.Options(**values))
            if allowed is None:
                values[name] = getattr(defaults, name)
                continue
            if not shown:
                st.sidebar.subheader(heading)
                shown = True
            values[name] = _option(name, allowed)
    options = me.normalise(me.Options(**values))
    query = me.to_query(options)
    if st.query_params.to_dict() != query:
        st.query_params.from_dict(query)
    return options


def page_link(options: me.Options) -> str:
    """The address of the page at this setup."""
    query = me.to_query(options)
    return (st.context.url or "") + (f"?{urlencode(query)}" if query else "")


def share(options: me.Options) -> None:
    """A link to the page at this setup, to copy."""
    with st.popover("Share this setup", icon=":material/link:"):
        st.caption("The address of the page follows the sidebar: this link opens it at "
                   "the setup it shows now.")
        st.code(page_link(options), language=None)


@st.cache_data(show_spinner="Making the PDF…")
def pdf(options: me.Options) -> bytes:
    return me.pdf_document(options)


def _ask_for_pdf(options: me.Options) -> None:
    st.session_state["pdf_for"] = options


@st.fragment(run_every=1.0)
def installing_matplotlib() -> None:
    """Installs matplotlib, which the site leaves out until a PDF is asked for, looking
    each second whether it is in; then the page runs again, and makes the PDF."""
    task = st.session_state.get("matplotlib_install")
    if task is None:
        task = st.session_state["matplotlib_install"] = me.install_matplotlib()
    if not task.done():
        st.button("Installing matplotlib…", icon=":material/hourglass_top:", disabled=True,
                  key="installing_matplotlib",
                  help="matplotlib makes the PDF: the site installs it when one is first "
                       "asked for.")
        return
    if (failure := task.exception()) is not None or not me.matplotlib_installed():
        why = f": {failure}" if failure is not None else ""
        st.error(f"matplotlib, which makes the PDF, did not install{why}. Loading the page "
                 "again tries again.", icon=":material/error:")
        return
    st.rerun()


def pdf_download(options: me.Options) -> None:
    """A button that makes the PDF of the setup, which a second button then downloads; on
    the site, matplotlib installs in between, the first time.

    Changing the setup brings back the first."""
    if st.session_state.get("pdf_for") != options:
        st.button("Equations as PDF", icon=":material/picture_as_pdf:", key="make_pdf",
                  on_click=_ask_for_pdf, args=(options,),
                  help="Makes the PDF in the browser, which takes a few seconds, and the "
                       "first time some more, to install matplotlib.")
        return
    if not me.matplotlib_installed():
        # A fragment's block takes all the width the row leaves: this one, only its button's
        with st.container(width="content"):
            installing_matplotlib()
        return
    st.download_button("Download the PDF", pdf(options), file_name="model_equations.pdf",
                       mime="application/pdf", icon=":material/download:", key="download_pdf",
                       type="primary")


options = setup()
# The sidebar's bug report names the setup on show
st.session_state["report_setup"] = page_link(options)

st.title("Model equations")
st.caption("Pick a setup in the sidebar. The page sets out the equations the package solves "
           "for it, and the symbols with the Julia keyword, field or method that sets each.")
st.markdown(me.summary(options))
if reasons := me.unsupported(options):
    st.warning("This setup is beyond the discretization: " + " ".join(reasons),
               icon=":material/warning:")

# What a visitor takes away, at the top rather than at the end of a long page. A row
# that wraps, rather than columns, which squash on a narrow screen.
with st.container(horizontal=True, vertical_alignment="center"):
    share(options)
    st.download_button("Equations as LaTeX", me.latex_document(options),
                       file_name="model_equations.tex", mime="application/x-tex",
                       icon=":material/download:", key="download_tex")
    pdf_download(options)
    st.download_button("Setup as JSON", me.to_config(options), file_name="setup.json",
                       mime="application/json", icon=":material/data_object:",
                       key="download_json")
    st.download_button("Julia script", js.script(options), file_name="setup.jl",
                       mime="text/x-julia", icon=":material/code:", key="download_jl")

equations_tab, symbols_tab, script_tab = st.tabs(
    [":material/function: Equations", ":material/table: Symbols", ":material/code: Julia script"])

with equations_tab:
    with st.container(horizontal=True, gap="medium"):
        describe = st.toggle("Show equation description", value=True, key="show_description")
        show_assumptions = st.toggle("Show model assumptions", value=False,
                                     key="show_assumptions")
        show_source = st.toggle("Show LaTeX source", value=False, key="show_source",
                                help="Put the LaTeX of each equation under it, to copy.")

    if show_assumptions:
        st.subheader("Assumptions")
        st.markdown("\n".join(f"- {text}" for text in me.assumptions(options)))

    for section, numbers in me.numbered(options):
        st.subheader(section.title)
        if describe and section.text:
            st.markdown(section.text)
        for equation, number in zip(section.equations, numbers):
            st.latex(me.tagged(equation, number))
            if show_source:
                st.code(equation, language="latex")
        if describe and section.after:
            st.markdown(section.after)

with symbols_tab:
    st.caption("Each symbol of the equations, with the Julia keyword, field or method that "
               "sets it; each exported name opens its entry in the API reference.")
    st.markdown(me.symbol_table(options, link=api.link))

with script_tab:
    st.caption("The setup as IncompressibleCFD.jl builds and runs it. The values are examples "
               "to change; the script runs in the app's Julia project, or wherever the package "
               "is installed.")
    st.code(js.script(options), language="julia")
