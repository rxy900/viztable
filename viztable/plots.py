def _to_pandas(data):
    try:
        import polars as pl
        if isinstance(data, pl.DataFrame):
            try:
                return data.to_pandas()
            except ImportError:
                import io
                import pandas as pd
                buf = io.BytesIO()
                data.write_csv(buf)
                buf.seek(0)
                return pd.read_csv(buf)
    except ImportError:
        pass
    return data

HV_COLORS = [
    '#378ADD', '#EF9F27', '#639922', '#D4537E',
    '#7F77DD', '#A32D2D', '#17BECF', '#BCBD22',
]

_HV_THEME_YAML = '''
attrs:
  figure:
    background_fill_color: "#FFFFFF"
    border_fill_color:      "#FFFFFF"
    outline_line_color:     "#E8E6E0"
    toolbar_location:       null
  Grid:
    grid_line_color:        "#E8E6E0"
    grid_line_width:        0.6
    grid_line_alpha:        0.9
    minor_grid_line_color:  null
  Axis:
    axis_line_color:        null
    major_tick_line_color:  null
    minor_tick_line_color:  null
    major_label_text_color: "#888780"
    major_label_text_font_size: "10pt"
    axis_label_text_color:  "#5F5E5A"
    axis_label_text_font_size: "11pt"
    axis_label_text_font_style: "normal"
  Title:
    text_color:             "#5F5E5A"
    text_font_size:         "12pt"
    text_font_style:        "normal"
  Legend:
    background_fill_color:  "#FFFFFF"
    background_fill_alpha:  0.92
    border_line_color:      "#D3D1C7"
    border_line_width:      0.8
    label_text_color:       "#444441"
    label_text_font_size:   "10pt"
    glyph_width:            22
    spacing:                4
    padding:                8
    location:               "bottom_left"
    click_policy:           "hide"
'''

_hv_theme_cache = None

def _apply_hv_theme():
    global _hv_theme_cache
    if _hv_theme_cache is not None:
        return _hv_theme_cache
    try:
        import yaml
        import bokeh.themes as bthemes
        import panel as pn
        theme_dict = yaml.safe_load(_HV_THEME_YAML)
        _hv_theme_cache = bthemes.Theme(json=theme_dict)
        pn.extension(theme=_hv_theme_cache)
    except Exception:
        _hv_theme_cache = False
    return _hv_theme_cache

def _hv_polish_hook(plot, element):
    try:
        from bokeh.models import Span
        p = plot.handles['plot']
        if p.legend:
            p.legend[0].click_policy = 'hide'
    except Exception:
        pass

def plot_by_unique_values(data, split_column, x=None, y=None, hue=None, col=None, row=None, kind='scatter', sharey=False, **kwargs):
    import math
    import matplotlib.pyplot as plt
    data = _to_pandas(data)
    
    unique_values = data[split_column].unique()
    
    print(f"Creating {len(unique_values)} plots for unique values in '{split_column}': {list(unique_values)}")
    
    y_lim = None
    if sharey and y is not None and y in data.columns:
        y_min = data[y].min()
        y_max = data[y].max()
        import pandas as pd
        if not (pd.isna(y_min) or pd.isna(y_max)):
            padding = (y_max - y_min) * 0.05 or 1.0
            y_lim = (y_min - padding, y_max + padding)
    
    for i, value in enumerate(unique_values, 1):
        filtered_data = data[data[split_column] == value].copy()
        
        try:
            fig = plot_matplotlib(
                data=filtered_data,
                x=x,
                y=y,
                hue=hue,
                col=col,
                row=row,
                kind=kind,
                sharey=sharey,
                **kwargs
            )
            
            fig.suptitle(f'{split_column}: {value}', fontsize=14, y=1.02)
            if y_lim is not None:
                for ax in fig.axes:
                    ax.set_ylim(y_lim)
            plt.show()
            
        except Exception as e:
            print(f"Error creating plot for {split_column} = {value}: {str(e)}")
            continue

def plot_matplotlib(data, x=None, y=None, hue=None, col=None, row=None,
                    kind='scatter', figsize=(6, 6*0.6), subplot_aspect=0.6,
                    sharey=False, suptitle=None, **kwargs):
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        'font.family':        'DejaVu Sans',
        'font.size':           11,
        'figure.dpi':          150,
        'figure.facecolor':   'white',
        'axes.facecolor':     'white',
        'axes.spines.top':    False,
        'axes.spines.right':  False,
        'axes.spines.left':   False,
        'axes.spines.bottom': False,
        'axes.grid':          True,
        'grid.color':         '#E8E6E0',
        'grid.linewidth':      0.6,
        'grid.alpha':          0.8,
        'lines.linewidth':     2.0,
        'lines.solid_capstyle': 'round',
        'xtick.bottom':       False,
        'ytick.left':         False,
        'xtick.color':        '#888780',
        'ytick.color':        '#888780',
        'xtick.labelsize':     10,
        'ytick.labelsize':     10,
    })

    data = _to_pandas(data)
    data = data.reset_index(drop=True)

    if x is not None and x in data.columns:
        if hue is not None and hue in data.columns:
            data = data.sort_values(by=[x, hue])
        else:
            data = data.sort_values(by=[x])

    col_vals = [None]
    row_vals = [None]

    if col and col in data.columns:
        col_vals = list(data[col].dropna().unique())
    if row and row in data.columns:
        row_vals = list(data[row].dropna().unique())

    ncols = len(col_vals)
    nrows = len(row_vals)

    faceting = (ncols > 1 or nrows > 1)
    if faceting:
        subplot_w = figsize[0]
        subplot_h = subplot_w * subplot_aspect
        total_figsize = (subplot_w * ncols, subplot_h * nrows)
    else:
        total_figsize = figsize

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=total_figsize,
        squeeze=False,
        sharey=sharey
    )

    _PALETTE = [
        '#378ADD', '#EF9F27', '#639922', '#D4537E',
        '#7F77DD', '#A32D2D', '#17BECF', '#BCBD22',
    ]

    if hue and hue in data.columns:
        hue_vals = list(data[hue].dropna().unique())
        color_map = {h: _PALETTE[i % len(_PALETTE)] for i, h in enumerate(hue_vals)}
    else:
        hue_vals = [None]
        color_map = {None: _PALETTE[0]}

    for i, r in enumerate(row_vals):
        for j, c in enumerate(col_vals):
            ax = axes[i][j]

            subset = data.copy()
            if r is not None:
                subset = subset[subset[row] == r]
            if c is not None:
                subset = subset[subset[col] == c]

            if subset.empty:
                ax.set_visible(False)
                continue

            for h in hue_vals:
                sub = subset if h is None else subset[subset[hue] == h]
                if sub.empty:
                    continue

                label = str(h) if h is not None else None
                color = color_map[h]

                if kind == 'scatter':
                    ax.scatter(sub[x], sub[y], label=label, color=color,
                               zorder=3, **kwargs)

                elif kind == 'line':
                    ax.plot(sub[x], sub[y], label=label, color=color,
                            solid_capstyle='round', zorder=3, **kwargs)

                elif kind == 'line_marker':
                    ax.plot(sub[x], sub[y], label=label, color=color,
                            marker='o', markersize=8,
                            solid_capstyle='round', zorder=3, **kwargs)

                elif kind == 'bar':
                    ax.bar(sub[x], sub[y], label=label, color=color,
                           zorder=3, **kwargs)

                else:
                    raise ValueError(f"Unsupported plot kind: {kind}")

            title_parts = []
            if col and c is not None:
                title_parts.append(f"{col}: {c}")
            if row and r is not None:
                title_parts.append(f"{row}: {r}")
            if title_parts:
                ax.set_title(" | ".join(title_parts),
                             fontsize=11, color='#5F5E5A',
                             fontweight='normal', pad=10)

            if x:
                ax.set_xlabel(x, fontsize=11, color='#5F5E5A', labelpad=8)
            if y:
                ax.set_ylabel(y, fontsize=11, color='#5F5E5A', labelpad=8)

            if hue and hue_vals != [None]:
                ax.legend(
                    loc='best',
                    frameon=True,
                    framealpha=0.92,
                    edgecolor='#D3D1C7',
                    fancybox=False,
                    fontsize=10,
                    labelcolor='#444441',
                    handlelength=1.8,
                    handleheight=0.8,
                    borderpad=0.7,
                    labelspacing=0.45,
                )

    if suptitle:
        fig.suptitle(suptitle, fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout(pad=1.5)
    return fig

def plot_seaborn(data, x=None, y=None, hue=None, col=None, row=None,
                 kind='scatter', sharey=False, subplot_w_in=6.0,
                 subplot_aspect=0.6, suptitle=None, **kwargs):
    import seaborn as sns
    import matplotlib.pyplot as plt
    import pandas as pd

    sns.set_theme(style="white", font="DejaVu Sans")
    plt.rcParams.update({
        'font.size':              11,
        'figure.dpi':             150,
        'figure.facecolor':       'white',
        'axes.facecolor':         'white',
        'axes.titlesize':         12,
        'axes.titleweight':       'normal',
        'axes.titlecolor':        '#5F5E5A',
        'axes.labelsize':         11,
        'axes.labelcolor':        '#5F5E5A',
        'xtick.labelsize':        10,
        'ytick.labelsize':        10,
        'xtick.color':            '#888780',
        'ytick.color':            '#888780',
        'axes.spines.top':        False,
        'axes.spines.right':      False,
        'axes.spines.left':       False,
        'axes.spines.bottom':     False,
        'xtick.bottom':           False,
        'ytick.left':             False,
        'axes.grid':              True,
        'grid.color':             '#E8E6E0',
        'grid.linewidth':          0.6,
        'grid.alpha':              0.9,
        'legend.frameon':         True,
        'legend.framealpha':       0.92,
        'legend.edgecolor':       '#D3D1C7',
        'legend.fontsize':         10,
        'legend.labelcolor':      '#444441',
        'legend.handlelength':     1.8,
        'legend.borderpad':        0.7,
        'legend.labelspacing':     0.45,
        'legend.fancybox':        False,
    })

    _SNS_PALETTE = [
        '#378ADD', '#EF9F27', '#639922', '#D4537E',
        '#7F77DD', '#A32D2D', '#17BECF', '#BCBD22',
    ]
    if hue_arg := (hue if hue and hue in data.columns else None):
        hue_vals = list(data[hue_arg].dropna().unique())
        _palette = {h: _SNS_PALETTE[i % len(_SNS_PALETTE)]
                    for i, h in enumerate(hue_vals)}
    else:
        _palette = None

    data = _to_pandas(data)
    data = data.reset_index(drop=True)
    if isinstance(col, list): col = col[0] if col else None
    if isinstance(row, list): row = row[0] if row else None
    if isinstance(hue, list): hue = hue[0] if hue else None
    if x is not None and x in data.columns:
        sort_cols = [x, hue] if hue and hue in data.columns else [x]
        data = data.sort_values(by=sort_cols)
    kwargs.pop('sharey', None)
    hue_arg = hue if hue and hue in data.columns else None

    if _palette is not None:
        kwargs.setdefault('palette', _palette)

    _sns_height = subplot_w_in * subplot_aspect
    _sns_aspect = 1.0 / subplot_aspect
    kwargs.setdefault('height', _sns_height)
    kwargs.setdefault('aspect', _sns_aspect)

    if kind in ['scatter', 'line']:
        g = sns.relplot(data=data, x=x, y=y, hue=hue_arg, col=col, row=row, kind=kind,
                        facet_kws={'sharey': sharey}, **kwargs)
    elif kind == 'line_marker':
        g = sns.relplot(data=data, x=x, y=y, hue=hue_arg, col=col, row=row, kind='line',
                        marker='o', dashes=False,
                        facet_kws={'sharey': sharey}, **kwargs)
    elif kind in ['bar', 'point', 'strip', 'swarm', 'box', 'violin']:
        g = sns.catplot(data=data, x=x, y=y, hue=hue_arg, col=col, row=row, kind=kind,
                        sharey=sharey, **kwargs)
    elif kind in ['hist', 'kde', 'ecdf']:
        g = sns.displot(data=data, x=x, hue=hue_arg, col=col, row=row, kind=kind,
                        facet_kws={'sharey': sharey}, **kwargs)
    else:
        raise ValueError(f"Unsupported plot kind: {kind}")

    if col and row:
        g.set_titles(template="{col_var}: {col_name} | {row_var}: {row_name}")
    elif col:
        g.set_titles(template="{col_var}: {col_name}")
    elif row:
        g.set_titles(template="{row_var}: {row_name}")

    for ax in g.axes.flat:
        if kind == 'bar' and hasattr(ax, 'containers'):
            for container in ax.containers:
                ax.bar_label(container, fmt='%.1f', label_type='edge', padding=2)
        ax.set_xlabel(ax.get_xlabel(), labelpad=8)
        ax.set_ylabel(ax.get_ylabel(), labelpad=8)

    if hasattr(g, '_legend') and g._legend is not None:
        g._legend.remove()
        for ax in g.axes.flat:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(handles, labels, loc='best', title='')

    g.set_axis_labels(x, y)

    if suptitle:
        g.figure.suptitle(suptitle, fontsize=14, fontweight='bold', y=1.01)

    plt.tight_layout(pad=1.5)

def plot_hvplot(data, x=None, y=None, hue=None, col=None, row=None,
                kind='scatter', sharey=False, panel_width=900, **kwargs):
    import hvplot.pandas
    import holoviews as hv
    import panel as pn
    from holoviews import opts as hv_opts
    data = _to_pandas(data)

    _apply_hv_theme()

    KIND_MAP = {
        'scatter':     'scatter',
        'line':        'line',
        'line_marker': 'line',
        'bar':         'bar',
        'hist':        'hist',
        'kde':         'kde',
        'box':         'box',
        'violin':      'violin',
    }

    if kind not in KIND_MAP:
        raise ValueError(
            f"hvplot does not support kind='{kind}'. "
            f"Supported: {sorted(KIND_MAP)}."
        )

    hvplot_kind = KIND_MAP[kind]
    kwargs.pop('marker', None)
    kwargs.pop('size', None)

    if hue and hue in data.columns:
        hue_vals = list(data[hue].dropna().unique())
        _color_key = {h: HV_COLORS[i % len(HV_COLORS)] for i, h in enumerate(hue_vals)}
    else:
        _color_key = None

    def _make_hv_plot(df, kw):
        kw = dict(kw)
        if _color_key is not None and 'color_key' not in kw:
            kw['color_key'] = _color_key
        kw.pop('hooks', None)
        if kind == 'line_marker':
            line_kw = dict(kw)
            dot_kw  = dict(kw)
            dot_kw['size'] = dot_kw.pop('marker_size', 18)
            p = df.hvplot.line(x=x, y=y, **line_kw) * df.hvplot.scatter(x=x, y=y, **dot_kw)
        elif kind in ('hist', 'kde'):
            p = getattr(df.hvplot, hvplot_kind)(x=x, **kw)
        else:
            p = getattr(df.hvplot, hvplot_kind)(x=x, y=y, **kw)
        try:
            p = p.opts(hv.opts.Curve(hooks=[_hv_polish_hook]),
                       hv.opts.Scatter(hooks=[_hv_polish_hook]))
        except Exception:
            pass
        return p

    groupby = []
    if col and col in data.columns:
        groupby.append(col)
    if row and row in data.columns:
        groupby.append(row)

    sort_cols = [c for c in [x, hue] if c and c in data.columns]
    if sort_cols:
        data = data.sort_values(by=sort_cols)

    hv_kwargs = dict(kwargs)
    hv_kwargs['shared_axes'] = False
    hv_kwargs.setdefault('grid', True)

    if hue and hue in data.columns:
        hv_kwargs['by'] = hue

    if groupby:
        col_vals = sorted(data[col].unique()) if col and col in data.columns else [None]
        row_vals = sorted(data[row].unique()) if row and row in data.columns else [None]

        from bokeh.models import CrosshairTool, Range1d

        panel_rows = []
        n_cols = max(1, len(col_vals))
        subplot_w = max(200, (int(panel_width * 0.9) // n_cols) - 10)
        subplot_h = max(120, int(subplot_w * 0.6))

        renderer_hv = hv.renderer('bokeh').instance(mode='server')

        if sharey and y and y in data.columns:
            _y_all = data[y].dropna()
            _pad = (_y_all.max() - _y_all.min()) * 0.05 or 1.0
            shared_y_range = Range1d(start=float(_y_all.min() - _pad),
                                     end=float(_y_all.max() + _pad))
        else:
            shared_y_range = None

        for row_val in row_vals:
            hv_plots = []
            bk_plots = []

            for col_val in col_vals:
                subset = data.copy()
                if col_val is not None:
                    subset = subset[subset[col] == col_val]
                if row_val is not None:
                    subset = subset[subset[row] == row_val]

                title_parts = []
                if col_val is not None:
                    title_parts.append(f'{col}={col_val}')
                if row_val is not None:
                    title_parts.append(f'{row}={row_val}')
                title = ' | '.join(title_parts)

                kw = dict(hv_kwargs, title=title, width=subplot_w, height=subplot_h)

                if subset.empty:
                    from bokeh.plotting import figure as bk_figure
                    placeholder = bk_figure(
                        title=f'{title} (no data)',
                        width=subplot_w, height=subplot_h,
                    )
                    placeholder.renderers = []
                    bk_plots.append(placeholder)
                    continue

                p = _make_hv_plot(subset, kw)
                hv_plots.append(p)
                bk_plots.append(renderer_hv.get_plot(p).state)

            shared_ch = CrosshairTool(overlay='auto')
            for bk in bk_plots:
                bk.tools = [t for t in bk.tools
                             if not isinstance(t, CrosshairTool)]
                bk.tools.append(shared_ch)
                if shared_y_range is not None:
                    bk.y_range = shared_y_range

            row_panes = [pn.pane.Bokeh(bk) for bk in bk_plots]
            panel_rows.append(pn.Row(*row_panes))

        plot = pn.Column(*panel_rows)
    else:
        hv_kwargs['width'] = max(400, int(panel_width * 0.9))
        hv_kwargs['height'] = max(200, int(hv_kwargs['width'] * 0.6))
        p = _make_hv_plot(data, hv_kwargs)
        import panel as pn
        plot = pn.panel(p)

    return plot

def plot_hvplot_single(data, x=None, y=None, hue=None, col=None, row=None,
                       kind='scatter', sharey=False, panel_width=900, **kwargs):
    import hvplot.pandas
    import holoviews as hv
    import panel as pn
    from holoviews import opts as hv_opts
    data = _to_pandas(data)

    _apply_hv_theme()

    KIND_MAP = {
        'scatter':     'scatter',
        'line':        'line',
        'line_marker': 'line',
        'bar':         'bar',
        'hist':        'hist',
        'kde':         'kde',
        'box':         'box',
        'violin':      'violin',
    }

    if kind not in KIND_MAP:
        raise ValueError(
            f"hvplot does not support kind='{kind}'. "
            f"Supported: {sorted(KIND_MAP)}."
        )

    hvplot_kind = KIND_MAP[kind]
    kwargs.pop('marker', None)
    kwargs.pop('size', None)

    if hue and hue in data.columns:
        hue_vals = list(data[hue].dropna().unique())
        _color_key = {h: HV_COLORS[i % len(HV_COLORS)] for i, h in enumerate(hue_vals)}
    else:
        _color_key = None

    def _make_hv_plot_single(df, kw):
        kw = dict(kw)
        if _color_key is not None and 'color_key' not in kw:
            kw['color_key'] = _color_key
        kw.pop('hooks', None)
        if kind == 'line_marker':
            line_kw = dict(kw)
            dot_kw  = dict(kw)
            dot_kw['size'] = dot_kw.pop('marker_size', 18)
            p = df.hvplot.line(x=x, y=y, **line_kw) * df.hvplot.scatter(x=x, y=y, **dot_kw)
        elif kind in ('hist', 'kde'):
            p = getattr(df.hvplot, hvplot_kind)(x=x, **kw)
        else:
            p = getattr(df.hvplot, hvplot_kind)(x=x, y=y, **kw)
        try:
            p = p.opts(hv.opts.Curve(hooks=[_hv_polish_hook]),
                       hv.opts.Scatter(hooks=[_hv_polish_hook]))
        except Exception:
            pass
        return p

    col_vals = sorted(data[col].unique()) if col and col in data.columns else None
    row_vals = sorted(data[row].unique()) if row and row in data.columns else None

    if not col_vals and not row_vals:
        return plot_hvplot(data, x=x, y=y, hue=hue, col=col, row=row,
                           kind=kind, sharey=sharey, panel_width=panel_width, **kwargs)

    sort_cols = [c for c in [x, hue] if c and c in data.columns]
    if sort_cols:
        data = data.sort_values(by=sort_cols)

    hv_kwargs = dict(kwargs)
    hv_kwargs.setdefault('grid', True)
    hv_kwargs['width'] = max(400, int(panel_width * 0.9))
    hv_kwargs['height'] = max(200, int(hv_kwargs['width'] * 0.6))
    if hue and hue in data.columns:
        hv_kwargs['by'] = hue

    if sharey and y and y in data.columns:
        from bokeh.models import Range1d
        _y_all = data[y].dropna()
        _pad = (_y_all.max() - _y_all.min()) * 0.05 or 1.0
        shared_y_range = Range1d(start=float(_y_all.min() - _pad),
                                  end=float(_y_all.max() + _pad))
    else:
        shared_y_range = None

    widgets = []
    if col_vals:
        col_widget = pn.widgets.Select(
            name=col, options=list(col_vals), value=col_vals[0],
            width=180
        )
        widgets.append(col_widget)
    else:
        col_widget = None

    if row_vals:
        row_widget = pn.widgets.Select(
            name=row, options=list(row_vals), value=row_vals[0],
            width=180
        )
        widgets.append(row_widget)
    else:
        row_widget = None

    depends_args = [w for w in [col_widget, row_widget] if w is not None]

    @pn.depends(*depends_args)
    def make_plot(*args):
        col_val = col_widget.value if col_widget else None
        row_val = row_widget.value if row_widget else None

        subset = data.copy()
        if col_val is not None:
            subset = subset[subset[col] == col_val]
        if row_val is not None:
            subset = subset[subset[row] == row_val]

        title_parts = []
        if col_val is not None:
            title_parts.append(f'{col}={col_val}')
        if row_val is not None:
            title_parts.append(f'{row}={row_val}')
        title = ' | '.join(title_parts)

        kw = dict(hv_kwargs, title=title)
        p = _make_hv_plot_single(subset, kw)

        try:
            renderer_hv = hv.renderer('bokeh').instance(mode='server')
            bk = renderer_hv.get_plot(p).state
            if shared_y_range is not None:
                bk.y_range = shared_y_range
            return pn.pane.Bokeh(bk)
        except Exception:
            pass
        return p

    layout = pn.Column(
        pn.Row(*widgets),
        make_plot,
        sizing_mode='stretch_width'
    )
    return layout

"""
# Assuming you have a DataFrame 'df' with columns 'category', 'x_val', 'y_val'
# This will create separate scatter plots for each unique value in 'category'
plot_by_unique_values(
    data=df,
    split_column='category',
    x='x_val',
    y='y_val',
    kind='scatter'
)

# Or for a bar plot with different styling
plot_by_unique_values(
    data=df,
    split_column='region',
    x='product',
    y='sales',
    kind='bar',
    palette='viridis'
)
"""
