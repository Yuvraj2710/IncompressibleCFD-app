"""What the pages' charts share: each comes with what it shows in words."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import validation as va

APP_REPOSITORY = "https://github.com/Yuvraj2710/IncompressibleCFD-app"

#: The colours of the charts, which read on the light and the dark theme alike: the
#: package's in a teal near the theme's, a reference's or a second curve's in orange, and
#: a guide in grey.
TEAL, ORANGE, GREY = "#1a9aa1", "#e07b39", "#8a9a9c"
#: A map's lightest colour, at a field's least value, or at zero between two of the colours
#: above; and the ink of what a map draws over its colours.
PAPER, INK = "#f4f1ea", "#1b2a2e"
#: The most blocks a map of a field draws along a direction, a field on more cells being
#: averaged over blocks of them; the most arrows it draws along its longer side, and how
#: long that side is, in pixels.
MAP_BLOCKS, MAP_ARROWS, MAP_SIZE = 64, 16, 320


def described(chart, summary: str, table: pd.DataFrame, width: int | str | None = None) -> None:
    """A chart with what it shows in words, for those who cannot see it: its summary as
    the description a screen reader reads and as a caption, and its data as a table. The
    chart fills the width unless given one in pixels, as a map keeps its own shape, or
    "content", for a chart that sizes itself."""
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


def blocks(edges: np.ndarray, most: int) -> np.ndarray:
    """The first cell of each block of cells along a direction whose cells have these edges:
    at most `most` blocks of as many cells, the last perhaps of fewer."""
    cells = len(edges) - 1
    return np.arange(0, cells, -(-cells // most))


def on_blocks(x: np.ndarray, y: np.ndarray, solid: np.ndarray, values: dict[str, np.ndarray],
              along_x: np.ndarray, along_y: np.ndarray) -> pd.DataFrame:
    """Values at the centres of cells, whose edges are x and y, averaged over blocks of them,
    those that start at the cells along_x and along_y, each by the areas of its cells that
    are not solid: a row for each block with fluid in it, with its edges x1, x2, y1, y2, its
    centre x, y, and its means of the values."""
    def summed(a):
        return np.add.reduceat(np.add.reduceat(a, along_x, axis=0), along_y, axis=1)
    areas = np.outer(np.diff(x), np.diff(y)) * ~solid
    weights = summed(areas)
    fluid = weights > 0
    ex, ey = x[np.append(along_x, len(x) - 1)], y[np.append(along_y, len(y) - 1)]
    x1, y1 = np.meshgrid(ex[:-1], ey[:-1], indexing="ij")
    x2, y2 = np.meshgrid(ex[1:], ey[1:], indexing="ij")
    columns = {"x1": x1, "x2": x2, "y1": y1, "y2": y2, "x": (x1 + x2) / 2, "y": (y1 + y2) / 2}
    columns |= {name: summed(v * areas) / np.where(fluid, weights, 1)
                for name, v in values.items()}
    return pd.DataFrame({name: column[fluid] for name, column in columns.items()})


def field_map(frame: pd.DataFrame, colour: alt.Color, title: str, summary: str,
              shown: dict[str, str], arrows: pd.DataFrame | None = None) -> None:
    """A map of a field over its rectangle, from (0, 0) to the far edges of frame's blocks
    (on_blocks), drawn to scale: the blocks coloured by their value, and over them arrows of
    equal length that point along (u, v), at the centres of arrows' blocks. The tooltips and
    the table give the columns of shown, under its titles."""
    lx, ly = frame["x2"].max(), frame["y2"].max()
    scale = MAP_SIZE / max(lx, ly)
    # The blocks overlap a little, to leave no seams
    wx, wy = 0.025 * (frame["x2"] - frame["x1"]), 0.025 * (frame["y2"] - frame["y1"])
    drawn = frame.assign(x1=(frame["x1"] - wx).clip(0, lx), x2=(frame["x2"] + wx).clip(0, lx),
                         y1=(frame["y1"] - wy).clip(0, ly), y2=(frame["y2"] + wy).clip(0, ly))
    x = alt.X("x1:Q", title="x", scale=alt.Scale(domain=[0, lx], nice=False))
    y = alt.Y("y1:Q", title="y", scale=alt.Scale(domain=[0, ly], nice=False))
    tooltip = [alt.Tooltip(f"{name}:Q", title=heading, format=".4g")
               for name, heading in shown.items()]
    # The legend goes beneath, so that two maps fit side by side
    colour = colour.legend(orient="bottom", direction="horizontal", titleOrient="left",
                           gradientLength=min(lx * scale, 240))
    chart = alt.Chart(drawn).mark_rect().encode(x=x, x2="x2:Q", y=y, y2="y2:Q", color=colour,
                                                tooltip=tooltip)
    if arrows is not None:
        # The arrow symbol points up, and turns clockwise by its angle in degrees
        pointing = arrows.assign(
            angle=(90 - np.degrees(np.arctan2(arrows["v"], arrows["u"]))) % 360)
        chart += alt.Chart(pointing).mark_point(
            shape="arrow", filled=True, size=196, color=INK, opacity=0.75).encode(
            x=alt.X("x:Q", title="x"), y=alt.Y("y:Q", title="y"),
            angle=alt.Angle("angle:Q", scale=None),
            tooltip=[alt.Tooltip(f"{name}:Q", format=".4g") for name in ("x", "y", "u", "v")])
    # The sizes are the rectangle's, the title, axes and legend coming on top
    chart = chart.properties(title=title, width=lx * scale, height=ly * scale,
                             autosize=alt.AutoSizeParams(type="pad"))
    described(chart, summary, frame[list(shown)].rename(columns=shown), width="content")
