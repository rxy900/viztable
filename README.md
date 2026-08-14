# viztable

An interactive data visualisation dashboard for Jupyter and Voila, built with ipyvuetify, ipywidgets, and multiple plotting backends (matplotlib, seaborn, hvplot).

## Features

- **Interactive dashboard** — load any CSV, configure axes, grouping, faceting and plot type from a sidebar, then render the plot instantly
- **Multiple backends** — matplotlib (always available), seaborn, and hvplot (interactive); selected automatically based on installed packages, or chosen manually
- **hvplot grid** — faceted subplots with shared crosshair hover per row and optional shared Y axis
- **hvplot (single)** — panel-widget-controlled single plot for navigating col/row facet values
- **Multi-column data filters** — add any number of column filters (include or exclude), applied with AND logic before plotting
- **Server-side file loading** — type a server path to load any CSV without uploading
- **Shared Y axis** — optional per-backend axis linking across faceted subplots

## Installation

```bash
# Core (matplotlib + seaborn)
pip install viztable

# With hvplot interactive backend
pip install "viztable[hvplot]"

# Everything
pip install "viztable[all]"
```

### Development install

```bash
git clone https://github.com/nci/viztable.git
cd viztable
pip install -e ".[all]"
```

## Quick start

### Voila dashboard

```python
# In a Jupyter notebook cell:
from viztable import VizTableDashboard

dashboard = VizTableDashboard(default_csv_path='summary_t2m.csv')
dashboard.display()
```

Run as a standalone app:

```bash
voila example_voila_dashboard.ipynb
```

### Plotting functions

```python
import pandas as pd
from viztable import plot_matplotlib, plot_seaborn, plot_hvplot

df = pd.read_csv('summary_t2m.csv')

# matplotlib
plot_matplotlib(df, x='lead_hours', y='rmse', hue='model', kind='line')

# seaborn (faceted)
plot_seaborn(df, x='lead_hours', y='rmse', hue='model',
             col='source', kind='line')

# hvplot (interactive, faceted grid)
p = plot_hvplot(df, x='lead_hours', y='rmse', hue='model',
                col='source', kind='line', panel_width=900)

# hvplot (single plot with panel widgets)
from viztable import plot_hvplot_single
p = plot_hvplot_single(df, x='lead_hours', y='rmse', hue='model',
                       col='source', row='variable', kind='scatter')
```

## Dashboard layout

```
┌──────────────────┬────────────────────────────────────────┐
│  Plot Controls   │  🔍 Data Filters  [summary text] [+ Add]│
│  X-axis          │  [ col ▼ ] [ Include ▼ ] [ values ▼ ] ✕ │
│  Y-axis          ├────────────────────────────────────────┤
│  Grouping        │                                         │
│  Hue / Split     │              Plot output                │
│  Faceting        │                                         │
│  Col / Row       │                                         │
│  Visualization   │                                         │
│  Backend ▼       │                                         │
│  Plot Type ▼     │                                         │
│  Shared Y ○      │                                         │
│  [Load Plot]     │                                         │
│  [Reset]         │                                         │
└──────────────────┴────────────────────────────────────────┘
```

## Supported plot types by backend

| Plot type | matplotlib | seaborn | hvplot |
|-----------|:----------:|:-------:|:------:|
| scatter   | ✓ | ✓ | ✓ |
| line      | ✓ | ✓ | ✓ |
| bar       | ✓ | ✓ | ✓ |
| point     |   | ✓ |   |
| strip     |   | ✓ |   |
| swarm     |   | ✓ |   |
| box       |   | ✓ | ✓ |
| violin    |   | ✓ | ✓ |
| hist      |   | ✓ | ✓ |
| kde       |   | ✓ | ✓ |

## Requirements

- Python ≥ 3.9
- pandas, numpy, matplotlib, seaborn
- ipywidgets ≥ 8, ipyvuetify ≥ 1.8, ipyfilechooser
- voila (for standalone deployment)
- **Optional:** hvplot, holoviews, panel, bokeh (for interactive backend)

## Project structure

```
viztable/
├── viztable/
│   ├── __init__.py       # public API
│   ├── plots.py          # plot_matplotlib, plot_seaborn, plot_hvplot,
│   │                     # plot_hvplot_single, plot_by_unique_values
│   └── dashboard.py      # VizTableDashboard class
├── example_voila_dashboard.ipynb
├── summary_t2m.csv       # example dataset
├── pyproject.toml
└── requirements.txt
```

## License

MIT
