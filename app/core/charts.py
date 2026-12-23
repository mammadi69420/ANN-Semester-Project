"""
Chart builders for the Streamlit demo (Altair).

One place owns the visual grammar so every page reads the same way:
  - colour is assigned by job: fixed categorical slots for identity, one blue ramp for
    magnitude, an accent + neutral grey when a single bar is the point;
  - marks are thin (2px lines, bars capped at 24px with a rounded data end);
  - grid and axes are solid hairlines that recede behind the data;
  - text always uses the text inks, never a series colour;
  - two or more series always get a legend, and every chart has hover tooltips.
Pages pair each chart with an expandable table of the same numbers.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import math

import altair as alt
import pandas as pd
import streamlit as st

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

# Categorical slots in their fixed order (blue, orange, aqua, yellow, magenta, green, violet, red).
# Light and dark are the same hues stepped for each surface.
_LIGHT = {
    "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2", "surface": "#ffffff",
    "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    "seq": ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
    "muted": "#c2c2c2", "good": "#0aac23", "critical": "#dc3c3d",
}
_DARK = {
    "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747", "surface": "#0e1117",
    "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
    "seq": ["#0e3d7e", "#1757ac", "#257de0", "#6aabf1", "#b6d5f8"],
    "muted": "#474747", "good": "#0aac23", "critical": "#dc3c3d",
}


def palette() -> Dict:
    """
    Colour roles for the configured Streamlit theme.

    The base theme set in .streamlit/config.toml decides (light unless it says dark).
    `st.context.theme` is deliberately not used: with a custom theme it reports the
    browser's colour-scheme preference, not the theme the page is actually drawn in.
    """
    try:
        if st.get_option("theme.base") == "dark":
            return _DARK
    except Exception:
        pass
    return _LIGHT


def series_colors(names: Sequence[str]) -> Dict[str, str]:
    """Maps series names to categorical slots in the given, fixed order."""
    slots = palette()["series"]
    return {name: slots[i % len(slots)] for i, name in enumerate(names)}


def _finish(chart: alt.TopLevelMixin, height: int) -> alt.TopLevelMixin:
    p = palette()
    return (
        chart.properties(height=height, background=p["surface"])
        .configure_view(stroke=None)
        .configure_axis(
            gridColor=p["grid"], gridWidth=1, domainColor=p["axis"], tickColor=p["axis"],
            labelColor=p["ink2"], titleColor=p["ink2"], labelFont=FONT, titleFont=FONT,
            labelFontSize=12, titleFontSize=12, titleFontWeight="normal", titlePadding=8,
        )
        .configure_legend(
            orient="top", title=None, labelColor=p["ink2"], labelFont=FONT, labelFontSize=12,
            symbolStrokeWidth=2, padding=0, offset=6, labelLimit=420,
        )
    )


def show(chart: alt.TopLevelMixin, key: Optional[str] = None) -> None:
    """Renders a chart at container width with our own styling (no Streamlit chart theme)."""
    try:
        st.altair_chart(chart, theme=None, width="stretch", key=key)
    except TypeError:  # Streamlit releases that predate the `width` argument
        st.altair_chart(chart, theme=None, use_container_width=True, key=key)


def table_toggle(df: pd.DataFrame, label: str = "View as table") -> None:
    """The accessible twin of a chart: the same numbers as a table."""
    with st.expander(label):
        try:
            st.dataframe(df, hide_index=True, width="stretch")
        except TypeError:
            st.dataframe(df, hide_index=True, use_container_width=True)


def line_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    series: Optional[str] = None,
    x_title: str = "",
    y_title: str = "",
    y_format: str = "",
    y_domain: Optional[List[float]] = None,
    series_order: Optional[List[str]] = None,
    log_y: bool = False,
    height: int = 300,
    rule_x: Optional[float] = None,
    rule_label: str = "",
    markers: bool = False,
    diagonal: Optional[List[float]] = None,
    x_domain: Optional[List[float]] = None,
) -> alt.TopLevelMixin:
    """
    Trend lines over a shared x axis. Hovering shows a crosshair with every series' value
    at that x. `rule_x` draws one annotated vertical marker (e.g. the chosen threshold),
    `markers` keeps a dot on every observation (for short series), and `diagonal=[lo, hi]`
    adds a grey y = x reference line.
    """
    p = palette()
    y_scale = alt.Scale(type="log" if log_y else "linear", zero=False, nice=True)
    if y_domain is not None:
        y_scale = alt.Scale(type="log" if log_y else "linear", domain=y_domain, clamp=True)
    y_axis = alt.Axis(title=y_title or None, format=y_format) if y_format else alt.Axis(title=y_title or None)
    if log_y:
        # One gridline per decade. Vega's default log axis also rules 2x..9x of every decade,
        # which buries the line under grid.
        positive = df[y][df[y] > 0]
        if len(positive):
            lo, hi = math.floor(math.log10(positive.min())), math.ceil(math.log10(positive.max()))
            decades = [10.0 ** e for e in range(lo, max(hi, lo + 1) + 1)]
            y_scale = alt.Scale(type="log", domain=[decades[0], decades[-1]], clamp=True)
            y_axis = alt.Axis(title=y_title or None, values=decades, format="~g" if lo >= -4 else ".0e")
    x_scale = alt.Scale(domain=x_domain, clamp=True) if x_domain else alt.Scale(zero=False, nice=False)
    whole = bool(len(df)) and bool((df[x] % 1 == 0).all())
    x_axis = alt.Axis(title=x_title or None, grid=False)
    if whole:
        distinct = sorted(set(int(v) for v in df[x]))
        x_axis = (alt.Axis(title=x_title or None, grid=False, values=distinct, format="d") if len(distinct) <= 12
                  else alt.Axis(title=x_title or None, grid=False, tickMinStep=1, format="d"))
    x_enc = alt.X(f"{x}:Q", scale=x_scale, axis=x_axis)
    y_enc = alt.Y(f"{y}:Q", scale=y_scale, axis=y_axis)

    base = alt.Chart(df)
    if series:
        order = series_order or list(dict.fromkeys(df[series].tolist()))
        colors = series_colors(order)
        color = alt.Color(
            f"{series}:N",
            scale=alt.Scale(domain=order, range=[colors[s] for s in order]),
            legend=alt.Legend(symbolType="stroke"),
        )
        lines = base.mark_line(strokeWidth=2, strokeJoin="round", strokeCap="round").encode(x_enc, y_enc, color)
    else:
        color = alt.value(p["series"][0])
        lines = base.mark_line(strokeWidth=2, strokeJoin="round", strokeCap="round", color=p["series"][0]).encode(
            x_enc, y_enc
        )

    hover = alt.selection_point(fields=[x], nearest=True, on="pointerover", empty=False, clear="pointerout")
    tooltip = [alt.Tooltip(f"{x}:Q", title=x_title or x)]
    if series:
        tooltip.append(alt.Tooltip(f"{series}:N", title="Series"))
    tooltip.append(alt.Tooltip(f"{y}:Q", title=y_title or y, format=y_format or ".4~g"))

    # Invisible wide targets capture the pointer; the visible dot gets a surface-coloured ring.
    targets = base.mark_point(size=400, opacity=0).encode(x_enc, y_enc, tooltip=tooltip).add_params(hover)
    dots = base.mark_point(size=70, filled=True, stroke=p["surface"], strokeWidth=2).encode(
        x_enc, y_enc, color=color, opacity=alt.condition(hover, alt.value(1), alt.value(0)),
    )
    crosshair = base.mark_rule(color=p["axis"], strokeWidth=1).encode(x_enc).transform_filter(hover)

    layers = [crosshair, lines, dots, targets]
    if markers:
        fixed = base.mark_point(size=70, filled=True, stroke=p["surface"], strokeWidth=2, opacity=1).encode(
            x_enc, y_enc, color=color
        )
        layers.insert(2, fixed)
    if diagonal is not None:
        ref = pd.DataFrame({"x": diagonal, "y": diagonal})
        layers.insert(0, alt.Chart(ref).mark_line(color=p["axis"], strokeWidth=1).encode(x="x:Q", y="y:Q"))
    if rule_x is not None:
        marker = pd.DataFrame({"x": [rule_x], "label": [rule_label]})
        layers.insert(0, alt.Chart(marker).mark_rule(color=p["ink2"], strokeWidth=1.5).encode(x="x:Q"))
        if rule_label:
            layers.append(
                alt.Chart(marker).mark_text(align="left", dx=6, dy=-4, baseline="top", color=p["ink2"],
                                            font=FONT, fontSize=12).encode(x="x:Q", y=alt.value(0), text="label:N")
            )
    return _finish(alt.layer(*layers), height)


def _headroom(values: pd.Series) -> alt.Scale:
    """
    A zero-based scale that ends a little above the tallest column, so the number printed on
    its cap has room and cannot run into the legend above the plot.
    """
    top = float(values.max()) if len(values) else 1.0
    return alt.Scale(domain=[0, max(top, 1e-9) * 1.12], nice=False)


def column_chart(
    df: pd.DataFrame,
    category: str,
    value: str,
    x_title: str = "",
    y_title: str = "",
    value_format: str = ".2f",
    y_domain: Optional[List[float]] = None,
    category_order: Optional[List[str]] = None,
    highlight: Optional[str] = None,
    height: int = 300,
) -> alt.TopLevelMixin:
    """
    One series of columns with the value printed on each cap. With `highlight`, that
    category takes the accent colour and the rest recede to grey (emphasis form).
    """
    p = palette()
    order = category_order or df[category].astype(str).tolist()
    data = df.assign(**{category: df[category].astype(str)})
    y_scale = alt.Scale(domain=y_domain, clamp=True) if y_domain else _headroom(data[value])
    x_enc = alt.X(f"{category}:N", sort=order, axis=alt.Axis(title=x_title or None, labelAngle=0, grid=False))
    y_enc = alt.Y(f"{value}:Q", scale=y_scale, axis=alt.Axis(title=y_title or None))
    if highlight is not None:
        fill = alt.condition(alt.datum[category] == str(highlight), alt.value(p["series"][0]), alt.value(p["muted"]))
    else:
        fill = alt.value(p["series"][0])
    tooltip = [alt.Tooltip(f"{category}:N", title=x_title or category),
               alt.Tooltip(f"{value}:Q", title=y_title or value, format=value_format)]
    bars = alt.Chart(data).mark_bar(size=24, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x_enc, y_enc, color=fill, tooltip=tooltip
    )
    labels = alt.Chart(data).mark_text(dy=-8, color=p["ink"], font=FONT, fontSize=12).encode(
        x_enc, y_enc, text=alt.Text(f"{value}:Q", format=value_format)
    )
    return _finish(bars + labels, height)


def grouped_columns(
    df: pd.DataFrame,
    category: str,
    series: str,
    value: str,
    y_title: str = "",
    value_format: str = ".2f",
    category_order: Optional[List[str]] = None,
    series_order: Optional[List[str]] = None,
    height: int = 320,
) -> alt.TopLevelMixin:
    """Two or more series side by side per category (e.g. our error next to the paper's)."""
    p = palette()
    cats = category_order or list(dict.fromkeys(df[category].tolist()))
    order = series_order or list(dict.fromkeys(df[series].tolist()))
    colors = series_colors(order)
    x_enc = alt.X(f"{category}:N", sort=cats, axis=alt.Axis(title=None, labelAngle=0, grid=False))
    offset = alt.XOffset(f"{series}:N", sort=order)
    y_enc = alt.Y(f"{value}:Q", scale=_headroom(df[value]), axis=alt.Axis(title=y_title or None))
    color = alt.Color(f"{series}:N", scale=alt.Scale(domain=order, range=[colors[s] for s in order]),
                      legend=alt.Legend(symbolType="square"))
    tooltip = [alt.Tooltip(f"{category}:N", title="Model"), alt.Tooltip(f"{series}:N", title="Source"),
               alt.Tooltip(f"{value}:Q", title=y_title or value, format=value_format)]
    bars = alt.Chart(df).mark_bar(size=22, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x_enc, offset, y_enc, color, tooltip=tooltip
    )
    labels = alt.Chart(df).mark_text(dy=-8, color=p["ink"], font=FONT, fontSize=12).encode(
        x_enc, offset, y_enc, text=alt.Text(f"{value}:Q", format=value_format)
    )
    return _finish(bars + labels, height)


def ranked_bars(
    df: pd.DataFrame,
    category: str,
    value: str,
    x_title: str = "",
    value_format: str = ".1f",
    highlight: Optional[str] = None,
    height_per_row: int = 28,
) -> alt.TopLevelMixin:
    """
    One series as horizontal bars, in the row order of `df`. Use it instead of columns when
    there are many categories or long names: the labels read left to right and never collide.
    """
    p = palette()
    data = df.assign(**{category: df[category].astype(str)})
    order = data[category].tolist()
    top = float(data[value].max()) if len(data) else 1.0
    y_enc = alt.Y(f"{category}:N", sort=order, axis=alt.Axis(title=None, grid=False, ticks=False, domain=False,
                                                              labelColor=p["ink"], labelFontSize=13, labelPadding=8))
    # Leave room on the right for the value printed after the longest bar
    x_enc = alt.X(f"{value}:Q", scale=alt.Scale(domain=[0, max(top, 1e-9) * 1.14], nice=False),
                  axis=alt.Axis(title=x_title or None, tickCount=5))
    if highlight is not None:
        fill = alt.condition(alt.datum[category] == str(highlight), alt.value(p["series"][0]), alt.value(p["muted"]))
    else:
        fill = alt.value(p["series"][0])
    tooltip = [alt.Tooltip(f"{category}:N", title=category),
               alt.Tooltip(f"{value}:Q", title=x_title or value, format=value_format)]
    bars = alt.Chart(data).mark_bar(size=16, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        y_enc, x_enc, color=fill, tooltip=tooltip
    )
    labels = alt.Chart(data).mark_text(align="left", dx=6, color=p["ink"], font=FONT, fontSize=12).encode(
        y_enc, x_enc, text=alt.Text(f"{value}:Q", format=value_format)
    )
    return _finish(bars + labels, max(90, height_per_row * len(data) + 48))


def probability_bars(
    df: pd.DataFrame,
    category: str,
    value: str,
    highlight: str,
    height_per_row: int = 30,
) -> alt.TopLevelMixin:
    """Class probabilities as ranked horizontal bars: the prediction in the accent, the rest grey."""
    p = palette()
    data = df.sort_values(value, ascending=False)
    order = data[category].tolist()
    y_enc = alt.Y(f"{category}:N", sort=order, axis=alt.Axis(title=None, grid=False, ticks=False, domain=False,
                                                              labelColor=p["ink"], labelFontSize=13, labelPadding=8))
    x_enc = alt.X(f"{value}:Q", scale=alt.Scale(domain=[0, 1]),
                  axis=alt.Axis(title=None, format=".0%", tickCount=5))
    fill = alt.condition(alt.datum[category] == highlight, alt.value(p["series"][0]), alt.value(p["muted"]))
    tooltip = [alt.Tooltip(f"{category}:N", title="Class"), alt.Tooltip(f"{value}:Q", title="Probability", format=".2%")]
    bars = alt.Chart(data).mark_bar(size=16, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        y_enc, x_enc, color=fill, tooltip=tooltip
    )
    labels = alt.Chart(data).mark_text(align="left", dx=6, color=p["ink"], font=FONT, fontSize=12).encode(
        y_enc, x_enc, text=alt.Text(f"{value}:Q", format=".1%")
    )
    return _finish(bars + labels, max(90, height_per_row * len(data) + 34))


def heatmap(
    df: pd.DataFrame,
    x: str,
    y: str,
    value: str,
    x_title: str = "",
    y_title: str = "",
    value_title: str = "",
    value_format: str = ".3f",
    x_order: Optional[List] = None,
    y_order: Optional[List] = None,
    height: int = 360,
    annotate: bool = False,
) -> alt.TopLevelMixin:
    """Magnitude on a grid: one blue ramp, light to dark, with a 2px gap between cells."""
    p = palette()
    x_enc = alt.X(f"{x}:O", sort=x_order, axis=alt.Axis(title=x_title or None, labelAngle=0, grid=False,
                                                         domain=False, ticks=False))
    y_enc = alt.Y(f"{y}:O", sort=y_order, axis=alt.Axis(title=y_title or None, grid=False, domain=False, ticks=False))
    color = alt.Color(f"{value}:Q", scale=alt.Scale(range=p["seq"]),
                      legend=alt.Legend(title=value_title or None, orient="right", gradientLength=140))
    tooltip = [alt.Tooltip(f"{y}:O", title=y_title or y), alt.Tooltip(f"{x}:O", title=x_title or x),
               alt.Tooltip(f"{value}:Q", title=value_title or value, format=value_format)]
    cells = alt.Chart(df).mark_rect(stroke=p["surface"], strokeWidth=2, cornerRadius=2).encode(
        x_enc, y_enc, color, tooltip=tooltip
    )
    if not annotate:
        return _finish(cells, height)
    lo, hi = float(df[value].min()), float(df[value].max())
    mid = lo + (hi - lo) * 0.55
    dark_text, light_text = ("#0b0b0b", "#ffffff")
    # Light cells take near-black text, dark cells white (reversed ramp in dark mode).
    on_high, on_low = (light_text, dark_text) if p is _LIGHT else (dark_text, light_text)
    text = alt.Chart(df).mark_text(font=FONT, fontSize=11).encode(
        x_enc, y_enc, text=alt.Text(f"{value}:Q", format=value_format),
        color=alt.condition(alt.datum[value] > mid, alt.value(on_high), alt.value(on_low)),
    )
    return _finish(cells + text, height)


def scatter(
    df: pd.DataFrame,
    x: str,
    y: str,
    label: str,
    x_title: str = "",
    y_title: str = "",
    x_format: str = "",
    y_format: str = "",
    log_x: bool = False,
    height: int = 320,
) -> alt.TopLevelMixin:
    """One series of labelled points (e.g. parameters vs accuracy for every ablation arm)."""
    p = palette()
    data = df.copy()
    x_scale = alt.Scale(zero=False, nice=True)
    x_axis = alt.Axis(title=x_title or None, format=x_format) if x_format else alt.Axis(title=x_title or None)
    middle = (float(data[x].min()) + float(data[x].max())) / 2
    if log_x:
        # One gridline per decade, with the domain padded so edge labels stay inside the plot.
        lo, hi = float(data[x].min()), float(data[x].max())
        d_lo, d_hi = lo / 1.6, hi * 1.6
        decades = [10.0 ** e for e in range(math.floor(math.log10(d_lo)), math.ceil(math.log10(d_hi)) + 1)]
        ticks = [v for v in decades if d_lo <= v <= d_hi] or decades
        x_scale = alt.Scale(type="log", domain=[d_lo, d_hi])
        x_axis = alt.Axis(title=x_title or None, values=ticks, format=x_format or "~s")
        middle = math.sqrt(lo * hi)
    data["_side"] = (data[x] > middle).map({True: "right", False: "left"})
    x_enc = alt.X(f"{x}:Q", scale=x_scale, axis=x_axis)
    y_enc = alt.Y(f"{y}:Q", scale=alt.Scale(zero=False, nice=True),
                  axis=alt.Axis(title=y_title or None, format=y_format) if y_format else alt.Axis(title=y_title or None))
    tooltip = [alt.Tooltip(f"{label}:N", title="Run"),
               alt.Tooltip(f"{x}:Q", title=x_title or x, format=x_format or ","),
               alt.Tooltip(f"{y}:Q", title=y_title or y, format=y_format or ".2f")]
    base = alt.Chart(data)
    points = base.mark_point(size=110, filled=True, color=p["series"][0], stroke=p["surface"],
                             strokeWidth=2, opacity=1).encode(x_enc, y_enc, tooltip=tooltip)
    text = dict(dy=-10, color=p["ink2"], font=FONT, fontSize=11)
    names_l = base.transform_filter(alt.datum._side == "left").mark_text(align="left", dx=9, **text).encode(
        x_enc, y_enc, text=f"{label}:N")
    names_r = base.transform_filter(alt.datum._side == "right").mark_text(align="right", dx=-9, **text).encode(
        x_enc, y_enc, text=f"{label}:N")
    return _finish(points + names_l + names_r, height)


def dot_chart(
    df: pd.DataFrame,
    category: str,
    value: str,
    x_title: str = "",
    y_title: str = "",
    value_format: str = ".2f",
    category_order: Optional[List[str]] = None,
    highlight: Optional[str] = None,
    height: int = 300,
) -> alt.TopLevelMixin:
    """
    One labelled dot per category on a zoomed value axis. Use it when the differences are
    small against the absolute level (accuracies in the 90s): position does not need a
    zero baseline the way bar length does. `highlight` marks the reference category.
    """
    p = palette()
    data = df.assign(**{category: df[category].astype(str)})
    order = category_order or data[category].tolist()
    lo, hi = float(data[value].min()), float(data[value].max())
    pad = max((hi - lo) * 0.35, abs(hi) * 0.01, 1e-6)
    x_enc = alt.X(f"{category}:N", sort=order, axis=alt.Axis(title=x_title or None, labelAngle=0, grid=False),
                  scale=alt.Scale(padding=0.8))
    y_enc = alt.Y(f"{value}:Q", scale=alt.Scale(domain=[lo - pad, hi + pad], nice=True, zero=False),
                  axis=alt.Axis(title=y_title or None))
    if highlight is not None:
        fill = alt.condition(alt.datum[category] == str(highlight), alt.value(p["series"][0]), alt.value(p["ink2"]))
    else:
        fill = alt.value(p["series"][0])
    tooltip = [alt.Tooltip(f"{category}:N", title=x_title or category),
               alt.Tooltip(f"{value}:Q", title=y_title or value, format=value_format)]
    dots = alt.Chart(data).mark_point(size=180, filled=True, opacity=1, stroke=p["surface"], strokeWidth=2).encode(
        x_enc, y_enc, color=fill, tooltip=tooltip
    )
    labels = alt.Chart(data).mark_text(dy=-16, color=p["ink"], font=FONT, fontSize=12).encode(
        x_enc, y_enc, text=alt.Text(f"{value}:Q", format=value_format)
    )
    return _finish(dots + labels, height)
