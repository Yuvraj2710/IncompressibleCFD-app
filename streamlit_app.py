"""The app of IncompressibleCFD.jl.

    pip install -r requirements.txt
    streamlit run streamlit_app.py

With requirements-local.txt in place of requirements.txt, the app runs a setup in Julia
too, on a page of its own.

build_site.py builds the app into a site that runs in the browser, which GitHub Pages
serves at https://yuvraj2710.github.io/IncompressibleCFD-app/.
"""

import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import streamlit as st

import feedback

REPOSITORY = "https://github.com/Yuvraj2710/IncompressibleCFD"
APP_REPOSITORY = feedback.REPOSITORY
#: Whether the app runs locally: Julia does not run in the browser, so the site leaves out the
#: page that runs a setup with it.
LOCAL = sys.platform != "emscripten"

st.set_page_config(page_title="IncompressibleCFD", page_icon=":material/cyclone:",
                   layout="wide")

# Room for narrow screens, such as a phone's: a long equation or a wide table scrolls
# in a box of its own, rather than push the whole page sideways. Streamlit centres an
# equation by shrinking its box to the equation's width, which would put the equation's
# number, which KaTeX sets at the right of the box, on the equation itself: the box
# takes the whole width instead, and KaTeX centres the equation in it.
st.html("""<style>
div:has(> [data-testid="stMarkdownContainer"] > .katex-display),
[data-testid="stMarkdownContainer"]:has(> .katex-display) { width: 100%; }
.katex-display > .katex > .katex-html:has(> .tag) { display: flex; align-items: baseline; }
.katex-display > .katex > .katex-html:has(> .tag) > .base:first-child { margin-left: auto; }
.katex-display > .katex > .katex-html > .tag { position: static; margin-left: auto; padding-left: 1em; }
.katex-display { overflow-x: auto; overflow-y: hidden; padding: 0.25rem 0; }
[data-testid="stMarkdownContainer"] table { display: block; max-width: 100%; overflow-x: auto; }
</style>""")

page = st.navigation({
    "The package": [
        st.Page("getting_started_page.py", title="Getting started", icon=":material/school:",
                default=True),
        st.Page("equations_page.py", title="Model equations", icon=":material/function:",
                url_path="model-equations"),
        st.Page("api_page.py", title="API reference", icon=":material/menu_book:",
                url_path="api-reference"),
        st.Page("verification_page.py", title="Verification", icon=":material/verified:",
                url_path="verification"),
        *([st.Page("run_page.py", title="Run a simulation", icon=":material/play_circle:",
                   url_path="run-simulation")] if LOCAL else []),
    ],
    "Validation gallery": [
        st.Page("cavity_page.py", title="Lid-driven cavity", icon=":material/crop_square:",
                url_path="lid-driven-cavity"),
        st.Page("step_page.py", title="Backward-facing step", icon=":material/stairs:",
                url_path="backward-facing-step"),
        st.Page("convection_page.py", title="Natural and mixed convection",
                icon=":material/heat:", url_path="natural-and-mixed-convection"),
        st.Page("non_newtonian_page.py", title="Non-Newtonian fluids",
                icon=":material/water_drop:", url_path="non-newtonian-fluids"),
        st.Page("turbulent_page.py", title="Turbulent flows", icon=":material/air:",
                url_path="turbulent-flows"),
        st.Page("two_phase_page.py", title="Two-phase flows", icon=":material/bubble_chart:",
                url_path="two-phase-flows"),
    ],
})
# A page that has a setup puts its link here as it runs; another page leaves none behind.
st.session_state.pop("report_setup", None)
page.run()

st.sidebar.divider()
# A row that wraps, rather than columns, which squash on a narrow screen.
with st.sidebar.container(horizontal=True):
    st.link_button(
        "Report a bug", icon=":material/bug_report:",
        url=feedback.bug_report_url(page.title, feedback.app_commit(),
                                    st.session_state.get("report_setup")),
        help="Opens a bug report on GitHub, filled in with this page.")
    st.link_button(
        "Open an issue", icon=":material/add_comment:", url=feedback.CHOOSE_ISSUE,
        help="An idea for the app, or a question: opens a new issue on GitHub.")
st.sidebar.caption(f"[IncompressibleCFD.jl]({REPOSITORY}) · [App source]({APP_REPOSITORY})")
