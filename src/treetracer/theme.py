"""
Global Plotly template state.

Change LIGHT_TEMPLATE / DARK_TEMPLATE here to try different chart themes.

Built-in Plotly templates:
  simple_white, plotly_white, plotly, plotly_dark, ggplot2, seaborn

Usage in callbacks:
    from .theme import set_template
    set_template(template_from_store)
    fig = build_some_figure()
"""

import plotly.graph_objects as go
import plotly.io as pio

# Transparent canvas so dark Plotly figures blend with Mantine cards instead
# of cutting out plotly_dark's near-black #111111 rectangle; 3D scene walls
# keep Mantine dark.8 (#1a1b1e) for subtle depth.
pio.templates["treetracer_dark"] = go.layout.Template(
    layout=dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        scene=dict(
            xaxis=dict(backgroundcolor="#1a1b1e"),
            yaxis=dict(backgroundcolor="#1a1b1e"),
            zaxis=dict(backgroundcolor="#1a1b1e"),
        ),
    )
)

LIGHT_TEMPLATE = "simple_white"
DARK_TEMPLATE = "plotly_dark+treetracer_dark"

_current = LIGHT_TEMPLATE


def get_template() -> str:
    return _current


def set_template(t: str | None) -> None:
    global _current
    _current = t or LIGHT_TEMPLATE
    pio.templates.default = _current
