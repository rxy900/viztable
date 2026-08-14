def plot_by_unique_values(data, split_column, x=None, y=None, hue=None, col=None, row=None, kind='scatter', sharey=False, **kwargs):
    """
    Generate separate Seaborn plots for each unique value in a specified column.
    
    Parameters:
    - data: pandas DataFrame containing the data.
    - split_column: column name to split data by (each unique value gets its own plot).
    - x, y, hue, col, row: column names for respective axes and facets.
    - kind: type of plot ('scatter', 'line', 'bar', etc.).
    - **kwargs: additional keyword arguments passed to plot_seaborn function.
    """
    import pandas as pd
    
    # Get unique values from the split column
    unique_values = data[split_column].unique()
    
    print(f"Creating {len(unique_values)} plots for unique values in '{split_column}': {list(unique_values)}")
    
    # Pre-compute global Y range for shared Y axis across split figures
    y_lim = None
    if sharey and y is not None and y in data.columns:
        y_min = data[y].min()
        y_max = data[y].max()
        if not (pd.isna(y_min) or pd.isna(y_max)):
            padding = (y_max - y_min) * 0.05 or 1.0
            y_lim = (y_min - padding, y_max + padding)
    
    # Create a plot for each unique value
    for i, value in enumerate(unique_values, 1):
        # Filter data for current unique value
        filtered_data = data[data[split_column] == value].copy()
#        filtered_data = filtered_data.sort_values(by=hue)
        
#        print(f"\nPlot {i}/{len(unique_values)}: {split_column} = {value} (n={len(filtered_data)} rows)")
        
        # Call the original plot_seaborn function with filtered data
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
            
            # Add a title to distinguish the plots
            fig.suptitle(f'{split_column}: {value}', fontsize=14, y=1.02)
            if y_lim is not None:
                for ax in fig.axes:
                    ax.set_ylim(y_lim)
            plt.show()
            
        except Exception as e:
            print(f"Error creating plot for {split_column} = {value}: {str(e)}")
            continue


def plot_matplotlib(data, x=None, y=None, hue=None, col=None, row=None,
                    kind='scatter', figsize=(6, 4), sharey=False, **kwargs):
    """
    Seaborn-like plotting using matplotlib only.

    Supports:
    - kind: 'scatter', 'line', 'bar'
    - hue grouping
    - simple faceting via col/row

    Parameters mirror plot_seaborn as much as possible.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    # ---- Basic validation ----
    if x is not None and x in data.columns:
        if hue is not None and hue in data.columns:
            data = data.sort_values(by=[x, hue])
        else:
            data = data.sort_values(by=[x])

    # ---- Faceting setup ----
    col_vals = [None]
    row_vals = [None]

    if col and col in data.columns:
        col_vals = list(data[col].dropna().unique())
    if row and row in data.columns:
        row_vals = list(data[row].dropna().unique())

    ncols = len(col_vals)
    nrows = len(row_vals)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(figsize[0]*ncols, figsize[1]*nrows),
        squeeze=False,
        sharey=sharey
    )

    # ---- Color mapping for hue ----
    if hue and hue in data.columns:
        hue_vals = list(data[hue].dropna().unique())
        cmap = plt.get_cmap("tab10")
        color_map = {h: cmap(i % 10) for i, h in enumerate(hue_vals)}
    else:
        hue_vals = [None]
        color_map = {None: "blue"}

    # ---- Plot loop ----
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
                    ax.scatter(sub[x], sub[y], label=label, color=color, **kwargs)

                elif kind == 'line':
                    ax.plot(sub[x], sub[y], label=label, color=color, **kwargs)

                elif kind == 'bar':
                    ax.bar(sub[x], sub[y], label=label, color=color, **kwargs)

                else:
                    raise ValueError(f"Unsupported plot kind: {kind}")

            # ---- Titles ----
            title_parts = []
            if col and c is not None:
                title_parts.append(f"{col}: {c}")
            if row and r is not None:
                title_parts.append(f"{row}: {r}")
            if title_parts:
                ax.set_title(" | ".join(title_parts))

            # ---- Styling ----
            ax.grid(True, alpha=0.3)
            if x:
                ax.set_xlabel(x)
            if y:
                ax.set_ylabel(y)

            ax.tick_params(axis='x', rotation=45)

            if hue:
                ax.legend(fontsize=8)

    plt.tight_layout()
    return fig


def plot_seaborn(data, x=None, y=None, hue=None, col=None, row=None, kind='scatter', sharey=False, **kwargs):
    """
    Generate a Seaborn plot with specified parameters.

    Parameters:
    - data: pandas DataFrame containing the data.
    - x, y, hue, col, row: column names for respective axes and facets.
    - kind: type of plot ('scatter', 'line', 'bar', etc.).
    - **kwargs: additional keyword arguments passed to the plotting function.
    """
    import seaborn as sns
    import matplotlib.pyplot as plt
    if x is not None and x in data.columns:
        data = data.sort_values(by=[x,hue])
    # Determine the appropriate Seaborn function based on the kind
    facet_kws = {'sharey': sharey}
    if kind in ['scatter', 'line']:
        # Use relplot for scatter and line plots
        g = sns.relplot(data=data, x=x, y=y, hue=hue, col=col, row=row, kind=kind,
                        facet_kws=facet_kws, **kwargs)
    elif kind in ['bar', 'point', 'strip', 'swarm', 'box', 'violin']:
        # Use catplot for categorical plots
        g = sns.catplot(data=data, x=x, y=y, hue=hue, col=col, row=row, kind=kind,
                        facet_kws=facet_kws, **kwargs)
    elif kind in ['hist', 'kde', 'ecdf']:
        # Use displot for distribution plots
        g = sns.displot(data=data, x=x, hue=hue, col=col, row=row, kind=kind,
                        facet_kws=facet_kws, **kwargs)
    else:
        raise ValueError(f"Unsupported plot kind: {kind}")
#    g.xticks(rotation=45)
        
#    g.set_xticklabels(g.get_xticklabels(), rotation=45)
    # Customize subplot titles
    if col and row:
        g.set_titles(template="{col_var}: {col_name} | {row_var}: {row_name}")
    elif col:
        g.set_titles(template="{col_var}: {col_name}")
    elif row:
        g.set_titles(template="{row_var}: {row_name}")

    for ax in g.axes.flat:
        ax.grid(True)
        # Only add bar labels for bar plots
        if kind == 'bar' and hasattr(ax, 'containers'):
            for container in ax.containers:
                ax.bar_label(container, fmt='%.1f', label_type='edge', padding=2)
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    # Position legend outside the plot if it exists
    if hasattr(g, '_legend') and g._legend is not None:
        g._legend.set_bbox_to_anchor((1.01, 0.5))
        g._legend.set_loc('center left')
    
#    g._legend.set_bbox_to_anchor((1.11, 0.5))
    g.set_axis_labels(x, y)
    
    plt.tight_layout()


def plot_hvplot(data, x=None, y=None, hue=None, col=None, row=None,
                kind='scatter', sharey=False, panel_width=900, **kwargs):
    """
    Generate an interactive hvplot visualisation.

    Supports kind: scatter, line, bar, hist, kde, box, violin.
    Raises ValueError for unsupported kinds so caller can fall back.

    Parameters mirror plot_seaborn as much as possible:
    - hue     → by= (colour grouping / overlay)
    - col/row → pn.Column of pn.Rows with responsive=True
    - sharey  → shared_axes=
    Returns a panel layout object.
    """
    import hvplot.pandas  # noqa: F401 – registers .hvplot accessor
    import holoviews as hv
    import panel as pn
    from holoviews import opts as hv_opts

    # Legend style applied to every plot: small font, inside the plot
    _legend_opts = hv_opts.NdOverlay(
        legend_position='top_right',
        legend_opts={
            'label_text_font_size': '8pt',
            'glyph_height': 8,
            'glyph_width': 8,
            'spacing': 1,
            'padding': 4,
        }
    )

    KIND_MAP = {
        'scatter': 'scatter',
        'line':    'line',
        'bar':     'bar',
        'hist':    'hist',
        'kde':     'kde',
        'box':     'box',
        'violin':  'violin',
    }

    if kind not in KIND_MAP:
        raise ValueError(
            f"hvplot does not support kind='{kind}'. "
            f"Supported: {sorted(KIND_MAP)}."
        )

    hvplot_kind = KIND_MAP[kind]

    # Build groupby list from col/row faceting dims
    groupby = []
    if col and col in data.columns:
        groupby.append(col)
    if row and row in data.columns:
        groupby.append(row)

    # Sort data by x then hue for consistent ordering
    sort_cols = [c for c in [x, hue] if c and c in data.columns]
    if sort_cols:
        data = data.sort_values(by=sort_cols)

    # Build hvplot kwargs
    hv_kwargs = dict(kwargs)
    hv_kwargs['shared_axes'] = False  # sharey handled post-render via shared Range1d
    hv_kwargs['grid'] = True

    if hue and hue in data.columns:
        hv_kwargs['by'] = hue

    if groupby:
        # Build the grid manually so that hue values are overlaid within each
        # subplot rather than split into separate subplots.
        # Iteration order: row-major (row outer, col inner) so .cols(n_col_vals)
        # produces the correct grid layout.
        col_vals = sorted(data[col].unique()) if col and col in data.columns else [None]
        row_vals = sorted(data[row].unique()) if row and row in data.columns else [None]

        from bokeh.models import CrosshairTool, Range1d

        panel_rows = []
        n_cols = max(1, len(col_vals))
        subplot_w = max(200, (panel_width // n_cols) - 10)
        subplot_h = max(180, subplot_w * 3 // 4)

        renderer_hv = hv.renderer('bokeh').instance(mode='server')

        # Pre-compute global Y range for sharey across all subplots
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
                    # Empty subset — insert a blank placeholder figure so the
                    # grid layout stays intact rather than crashing the renderer.
                    from bokeh.plotting import figure as bk_figure
                    placeholder = bk_figure(
                        title=f'{title} (no data)',
                        width=subplot_w, height=subplot_h,
                    )
                    placeholder.renderers = []
                    bk_plots.append(placeholder)
                    continue

                if kind in ('hist', 'kde'):
                    p = getattr(subset.hvplot, hvplot_kind)(x=x, **kw)
                else:
                    p = getattr(subset.hvplot, hvplot_kind)(x=x, y=y, **kw)
                try:
                    p = p.opts(_legend_opts)
                except Exception:
                    pass
                hv_plots.append(p)
                bk_plots.append(renderer_hv.get_plot(p).state)

            # Post-render: shared CrosshairTool per row (linked hover)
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
        # No faceting — single plot with fixed width
        hv_kwargs['width'] = max(400, panel_width - 20)
        hv_kwargs['height'] = max(300, int(hv_kwargs['width'] * 0.6))
        if kind in ('hist', 'kde'):
            plot = getattr(data.hvplot, hvplot_kind)(x=x, **hv_kwargs)
        else:
            plot = getattr(data.hvplot, hvplot_kind)(x=x, y=y, **hv_kwargs)
        try:
            plot = plot.opts(_legend_opts)
        except Exception:
            pass

    return plot



def plot_hvplot_single(data, x=None, y=None, hue=None, col=None, row=None,
                       kind='scatter', sharey=False, panel_width=900, **kwargs):
    """
    Generate a single interactive hvplot with Panel Select widgets to
    switch the displayed col/row facet value.

    When col and/or row are set, the user sees one plot at a time plus
    dropdowns to navigate between facet values.
    When neither col nor row is set, behaves identically to plot_hvplot.

    Parameters mirror plot_hvplot.
    Returns a panel layout object.
    """
    import hvplot.pandas  # noqa: F401
    import holoviews as hv
    import panel as pn
    from holoviews import opts as hv_opts

    KIND_MAP = {
        'scatter': 'scatter',
        'line':    'line',
        'bar':     'bar',
        'hist':    'hist',
        'kde':     'kde',
        'box':     'box',
        'violin':  'violin',
    }

    if kind not in KIND_MAP:
        raise ValueError(
            f"hvplot does not support kind='{kind}'. "
            f"Supported: {sorted(KIND_MAP)}."
        )

    hvplot_kind = KIND_MAP[kind]

    col_vals = sorted(data[col].unique()) if col and col in data.columns else None
    row_vals = sorted(data[row].unique()) if row and row in data.columns else None

    # If no faceting, fall back to plot_hvplot
    if not col_vals and not row_vals:
        return plot_hvplot(data, x=x, y=y, hue=hue, col=col, row=row,
                           kind=kind, sharey=sharey, panel_width=panel_width, **kwargs)

    # Sort data
    sort_cols = [c for c in [x, hue] if c and c in data.columns]
    if sort_cols:
        data = data.sort_values(by=sort_cols)

    # Build hv_kwargs
    hv_kwargs = dict(kwargs)
    hv_kwargs['grid'] = True
    hv_kwargs['width'] = max(400, panel_width - 20)
    hv_kwargs['height'] = max(300, int(hv_kwargs['width'] * 0.6))
    if hue and hue in data.columns:
        hv_kwargs['by'] = hue

    # Pre-compute shared Y range if sharey requested
    if sharey and y and y in data.columns:
        from bokeh.models import Range1d
        _y_all = data[y].dropna()
        _pad = (_y_all.max() - _y_all.min()) * 0.05 or 1.0
        shared_y_range = Range1d(start=float(_y_all.min() - _pad),
                                  end=float(_y_all.max() + _pad))
    else:
        shared_y_range = None

    # Legend style — larger font; will be moved outside post-render
    _legend_opts = hv_opts.NdOverlay(
        legend_position='top_right',
        legend_opts={'label_text_font_size': '12pt',
                     'glyph_height': 12, 'glyph_width': 12,
                     'spacing': 3, 'padding': 6}
    )

    # Panel Select widgets for col and row navigation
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

    # Reactive plot function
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
        if kind in ('hist', 'kde'):
            p = getattr(subset.hvplot, hvplot_kind)(x=x, **kw)
        else:
            p = getattr(subset.hvplot, hvplot_kind)(x=x, y=y, **kw)
        try:
            p = p.opts(_legend_opts)
        except Exception:
            pass

        # Post-render: legend outside + shared Y range
        try:
            renderer_hv = hv.renderer('bokeh').instance(mode='server')
            bk = renderer_hv.get_plot(p).state
            # Move legend outside the plot frame (to the right)
            if bk.legend:
                leg = bk.legend[0]
                bk.legend.remove(leg)
                bk.add_layout(leg, 'right')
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


# Example usage:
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
