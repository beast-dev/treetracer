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

# Mantine dark.7 (#242424) canvas blends with dark cards/body instead of
# cutting out plotly_dark's #111111 rectangle while keeping exported dark SVGs
# readable on light viewers; 3D scene walls use Mantine dark.8 (#1f1f1f) for
# subtle depth.
pio.templates["treetracer_dark"] = go.layout.Template(
    layout=dict(
        paper_bgcolor="#242424",
        plot_bgcolor="#242424",
        scene=dict(
            xaxis=dict(backgroundcolor="#1f1f1f"),
            yaxis=dict(backgroundcolor="#1f1f1f"),
            zaxis=dict(backgroundcolor="#1f1f1f"),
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
