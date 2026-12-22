"""Build the documentation app into a static site that runs in the browser.

GitHub Pages serves files and runs no Python, so the site runs the app with stlite:
Streamlit on Pyodide, in the visitor's browser. The page fetches the app's scripts as
files and installs the rest of requirements.txt. The solver is Julia, which does not
run in the browser: what the app shows of its results is worked out beforehand.

    python build_site.py site

builds the site into site/. A browser runs the site from a
web server only, for example ``python -m http.server --directory site``, since a page
opened from disk may not fetch files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from string import Template

APP = Path(__file__).resolve().parent

#: The stlite release the page loads, which comes with Streamlit 1.65.
STLITE = "1.13.0"
CDN = f"https://cdn.jsdelivr.net/npm/@stlite/browser@{STLITE}/build"

#: The script Streamlit runs, as the page mounts it.
ENTRYPOINT = "streamlit_app.py"

#: Requirements the page leaves out: stlite brings Streamlit, and the model equations page
#: installs matplotlib when a PDF is first asked for, so that the site starts without it.
LEFT_OUT = {"streamlit", "matplotlib"}

#: Scripts the page leaves out, which run only where the app runs locally: the page that runs
#: a setup with Julia, which does not run in the browser, and what runs it.
LOCAL_ONLY = {"run_page.py", "live_run.py"}

#: Settings for the site on top of .streamlit/config.toml: a visitor gets the menu of
#: someone viewing the app, without the developer's options.
SITE_CONFIG = {"client.toolbarMode": "viewer"}

#: Where GitHub Pages serves the site, which a link to it shows when shared.
SITE = "https://yuvraj2710.github.io/IncompressibleCFD-app/"

#: What a search result or a shared link says of the site.
DESCRIPTION = ("The models of IncompressibleCFD.jl, a Julia framework for 2D incompressible "
               "flow: their equations, verification and validation. Runs in the browser.")

#: The icon of the browser tab, there before Python loads: a cavity with the vortex
#: its lid drives, in the theme's primary colour.
FAVICON = "favicon.svg"
FAVICON_SVG = """\
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">
  <path d="M4 4v24h24V4" fill="none" stroke="{colour}" stroke-width="2"
        stroke-linejoin="round"/>
  <path d="M3 3h26" stroke="{colour}" stroke-width="3" stroke-linecap="round"/>
  <path d="M22.5 12.5A8 8 0 1 1 16 9" fill="none" stroke="{colour}" stroke-width="2"
        stroke-linecap="round"/>
  <path d="M15 6l4 3-4 3z" fill="{colour}"/>
</svg>
"""

#: Streamlit's colours, where the theme leaves them out.
STREAMLIT_COLOURS = {
    "light": {"backgroundColor": "#ffffff", "textColor": "#31333f", "primaryColor": "#ff4b4b"},
    "dark": {"backgroundColor": "#0e1117", "textColor": "#fafafa", "primaryColor": "#ff4b4b"},
}

#: The style of the page while stlite loads, in the colours of the app's theme: the
#: page then turns into the app without a flash of another colour.
LOADING_STYLE = Template("""\
    html, body { margin: 0; background: $light_background; color: $light_text; }
    .loading { box-sizing: border-box; min-height: 100vh; padding: 2rem;
               display: flex; flex-direction: column; align-items: center;
               justify-content: center; text-align: center;
               font-family: "Source Sans Pro", system-ui, sans-serif; }
    .loading h1 { font-family: "Source Serif Pro", Georgia, serif; font-weight: 600;
                  font-size: 2rem; margin: 1.25rem 0 0.25rem; }
    .loading p { margin: 0.25rem 0; max-width: 32rem; line-height: 1.5; }
    .loading-note { opacity: 0.75; font-size: 0.95rem; }
    .loading-spinner { width: 2.5rem; height: 2.5rem; border-radius: 50%;
                       border: 0.25rem solid color-mix(in srgb, $light_primary 20%, transparent);
                       border-top-color: $light_primary;
                       animation: spin 0.9s linear infinite; }
    @keyframes spin { to { transform: rotate(360deg); } }
    @media (prefers-reduced-motion: reduce) {
      .loading-spinner { animation-duration: 3s; }
    }
    @media (prefers-color-scheme: dark) {
      html, body { background: $dark_background; color: $dark_text; }
      .loading-spinner { border-color: color-mix(in srgb, $dark_primary 20%, transparent);
                         border-top-color: $dark_primary; }
    }""")

#: Where the page finds the files it mounts, relative to itself.
FILES = "files"

PAGE = """\
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no">
  <title>IncompressibleCFD</title>
  <meta name="description" content="{description}">
  <meta name="color-scheme" content="light dark">
  <meta property="og:type" content="website">
  <meta property="og:title" content="IncompressibleCFD">
  <meta property="og:description" content="{description}">
  <meta property="og:url" content="{site}">
  <meta name="twitter:card" content="summary">
  <link rel="icon" href="{favicon}" type="image/svg+xml">
  <link rel="stylesheet" href="{cdn}/stlite.css">
  <style>
{style}
  </style>
</head>
<body>
  <!-- stlite renders the app in place of what #root holds, once its script has loaded:
       until then a visitor sees what is coming rather than a blank page. -->
  <div id="root">
    <div class="loading" role="status" aria-live="polite">
      <div class="loading-spinner" aria-hidden="true"></div>
      <h1>IncompressibleCFD</h1>
      <p>The models of a Julia framework for 2D incompressible flow.</p>
      <p class="loading-note">Loading Python in your browser. The first visit takes up
        to a minute; later visits are quicker.</p>
    </div>
  </div>
  <noscript>The app runs Python in the browser, which needs JavaScript.</noscript>
  <script type="module">
    import {{ mount }} from "{cdn}/stlite.js";

    // stlite takes the address the page opens at as the app's own, and Streamlit picks
    // the page from what follows it. So mount at the app's address, then go back to a
    // page's, which a reload or a link may open: the site has a copy of this file there.
    const pages = {pages};
    const asked = new URL(location.href);
    const app = new URL(".", asked);
    app.search = asked.search;
    app.hash = asked.hash;
    history.replaceState(history.state, "", app);
    mount({options}, document.getElementById("root"));
    if (pages.includes(asked.pathname.slice(app.pathname.length))) {{
      history.replaceState(history.state, "", asked);
    }}
  </script>
</body>
</html>
"""


def sources() -> dict[str, Path]:
    """The files the app runs from, by where the page mounts them: its scripts, and in data/
    the precomputed results with their manifest and the package's API."""
    scripts = {path.name: path for path in sorted(APP.glob("*.py"))
               if path.name != Path(__file__).name and path.name not in LOCAL_ONLY}
    return scripts | {f"data/{path.name}": path for path in sorted((APP / "data").iterdir())
                      if path.suffix in (".csv", ".toml", ".json")}


#: The module the site holds the commit it was built from in, which the app reads.
BUILD_INFO = "build_info.py"


def build_commit() -> str:
    """The commit of the app the site is built from: GitHub's, in CI, else git's."""
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        found = subprocess.run(["git", "rev-parse", "HEAD"], cwd=APP, capture_output=True,
                               text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return ""
    return found.stdout.strip()


def pages() -> list[str]:
    """The address of each page of the app but the first, as streamlit_app.py sets it, less
    those of the scripts the page leaves out."""
    found = re.findall(r'st\.Page\("([^"]+)"[^)]*?url_path="([^"]+)"', (APP / ENTRYPOINT).read_text())
    return [address for script, address in found if script not in LOCAL_ONLY]


def requirements() -> list[str]:
    """What requirements.txt asks for, less what the page leaves out."""
    wanted = []
    for line in (APP / "requirements.txt").read_text().splitlines():
        requirement = line.split("#", 1)[0].strip()
        if requirement:
            name = re.match(r"[A-Za-z0-9_.-]+", requirement).group()
            if name.lower().replace("_", "-") not in LEFT_OUT:
                wanted.append(requirement)
    return wanted


def streamlit_config() -> dict:
    """The settings of .streamlit/config.toml and SITE_CONFIG, as stlite takes them."""
    path = APP / ".streamlit" / "config.toml"
    config = tomllib.loads(path.read_text()) if path.exists() else {}
    return flatten(config) | SITE_CONFIG


def flatten(settings: dict, prefix: str = "") -> dict:
    """Settings as Streamlit names them, with a dot for each table they are in: the
    theme's [theme.light] and [theme.dark] tables sit inside [theme]."""
    flat = {}
    for name, value in settings.items():
        if isinstance(value, dict):
            flat |= flatten(value, f"{prefix}{name}.")
        else:
            flat[f"{prefix}{name}"] = value
    return flat


def url(name: str, path: Path) -> str:
    """Where the page fetches a file: the hash of its content keeps a browser from
    mixing a file it holds from an older build with the newer ones."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return f"{FILES}/{name}?v={digest}"


def options(files: dict[str, Path]) -> dict:
    """What the page hands to stlite's mount."""
    return {
        "entrypoint": ENTRYPOINT,
        "requirements": requirements(),
        "files": {name: {"url": url(name, path)} for name, path in files.items()},
        "streamlitConfig": streamlit_config(),
    }


def theme_colours() -> dict[str, dict[str, str]]:
    """The page, text and primary colours of the light and the dark version of the app's
    theme: from [theme.light] or [theme.dark] of .streamlit/config.toml, then [theme],
    then Streamlit's own."""
    path = APP / ".streamlit" / "config.toml"
    theme = tomllib.loads(path.read_text()).get("theme", {}) if path.exists() else {}
    shared = {name: value for name, value in theme.items() if not isinstance(value, dict)}
    return {version: {name: theme.get(version, {}).get(name, shared.get(name, default))
                      for name, default in colours.items()}
            for version, colours in STREAMLIT_COLOURS.items()}


def loading_style() -> str:
    colours = theme_colours()
    return LOADING_STYLE.substitute(
        {f"{version}_{short}": colours[version][name]
         for version in colours
         for short, name in [("background", "backgroundColor"), ("text", "textColor"),
                             ("primary", "primaryColor")]})


def _script(value) -> str:
    """`value` as JavaScript in an HTML script element."""
    return json.dumps(value, indent=2).replace("<", "\\u003c").replace("\n", "\n    ")


def page(files: dict[str, Path]) -> str:
    """The HTML of the page that runs the app."""
    return PAGE.format(cdn=CDN, pages=json.dumps(pages()), options=_script(options(files)),
                       style=loading_style(), description=DESCRIPTION, site=SITE,
                       favicon=FAVICON)


def build(output: Path) -> dict[str, Path]:
    """Write the site into `output` and return the files the app runs from."""
    files = sources()
    for name, path in files.items():
        target = output / FILES / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    info = output / FILES / BUILD_INFO
    info.write_text(f'"""Written by build_site.py."""\n\nCOMMIT = {build_commit()!r}\n')
    files = files | {BUILD_INFO: info}
    html = page(files)
    (output / FAVICON).write_text(FAVICON_SVG.format(colour=theme_colours()["light"]["primaryColor"]))
    for name in ["index", *pages()]:
        (output / f"{name}.html").write_text(html)
    return files


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="the folder to write the site into")
    arguments = parser.parse_args(argv)
    files = build(arguments.output)
    print(f"Built the app from {len(files)} files with stlite {STLITE}.", file=sys.stderr)


if __name__ == "__main__":
    main()
