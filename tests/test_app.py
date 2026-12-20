"""The app's pages, driven by Streamlit's testing API.

They need the app's requirements, requirements.txt, so these tests skip themselves
without them.
"""

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent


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
