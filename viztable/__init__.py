"""
viztable — interactive data visualisation dashboard for Jupyter/Voila.

Quick start
-----------
>>> from viztable import VizTableDashboard
>>> dashboard = VizTableDashboard(default_csv_path='data.csv')
>>> dashboard.display()

Plotting functions are also available directly:

>>> from viztable import plot_matplotlib, plot_seaborn, plot_hvplot
"""

from viztable.plots import (
    plot_by_unique_values,
    plot_matplotlib,
    plot_seaborn,
    plot_hvplot,
    plot_hvplot_single,
)
from viztable.dashboard import VizTableDashboard

__version__ = "0.1.0"
__all__ = [
    "VizTableDashboard",
    "plot_by_unique_values",
    "plot_matplotlib",
    "plot_seaborn",
    "plot_hvplot",
    "plot_hvplot_single",
]
