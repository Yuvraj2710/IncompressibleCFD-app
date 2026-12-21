"""What the pages' charts share: each comes with what it shows in words."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import validation as va

APP_REPOSITORY = "https://github.com/Yuvraj2710/IncompressibleCFD-app"

#: The colours of the charts, which read on the light and the dark theme alike: the
#: package's in a teal near the theme's, a reference's or a second curve's in orange, and
#: a guide in grey.
TEAL, ORANGE, GREY = "#1a9aa1", "#e07b39", "#8a9a9c"


def described(chart, summary: str, table: pd.DataFrame, width: int | None = None) -> None:
    """A chart with what it shows in words, for those who cannot see it: its summary as
    the description a screen reader reads and as a caption, and its data as a table. The
    chart fills the width unless given one in pixels, as a map keeps its own shape."""
    st.altair_chart(chart.properties(description=summary), width=width or "stretch")
    st.caption(summary)
    with st.expander("Show the data", icon=":material/table:"):
        st.dataframe(table, hide_index=True, width="stretch")


def provenance(name: str) -> None:
    """Which script worked out data/name beforehand, and with which version of the package."""
    script, version = va.provenance(name)
    st.caption(f"Worked out beforehand by [`{script}`]({APP_REPOSITORY}/blob/main/{script}) "
               f"with IncompressibleCFD {version}.")


def profile(velocity: str, position: str, solution: tuple, reference: tuple | None,
            label: str, source: str | None, where: str, upright: bool) -> None:
    """A velocity profile: the solution, (positions, values), as a line, and the reference's
    points on it, if it has one. An upright profile, a velocity across a horizontal line
    such as u along x = 0.5, has its positions up the page."""
    frame = pd.DataFrame({position: solution[0], velocity: solution[1], "curve": label})
    frames, curves = [frame], [label]
    if reference is not None:
        cited = source[:source.index(")") + 1]       # its authors and year
        frames.append(pd.DataFrame({position: reference[0], velocity: reference[1],
                                    "curve": cited}))
        curves.append(cited)
    colour = alt.Color("curve:N", title=None, sort=curves, legend=alt.Legend(orient="bottom"),
                       scale=alt.Scale(domain=curves, range=[TEAL, ORANGE][:len(curves)]))
    tooltip = [alt.Tooltip(f"{position}:Q", format=".4g"), alt.Tooltip(f"{velocity}:Q", format=".4g")]
    across, along = alt.X(f"{velocity}:Q", title=velocity), alt.Y(f"{position}:Q", title=position)
    x, y = (across, along) if upright else (alt.X(f"{position}:Q", title=position),
                                            alt.Y(f"{velocity}:Q", title=velocity))
    # The line joins the points in order along the profile
    chart = alt.Chart(frame).mark_line().encode(x=x, y=y, color=colour, order=f"{position}:Q")
    summary = f"{velocity} along {where}: {label}, a line through {len(solution[0])} points"
    if reference is not None:
        chart += alt.Chart(frames[1]).mark_point(filled=True, size=50, opacity=1).encode(
            x=x, y=y, color=colour, tooltip=tooltip)
        summary += f", and the {len(reference[0])} points of {source}"
    table = pd.concat(frames).rename(columns={"curve": "Curve"})
    described(chart.properties(title=f"{velocity} along {where}"), f"{summary}.", table)
