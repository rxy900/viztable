"""
Interactive Jupyter UI for viz_table plotting using ipyvuetify.

Provides a dashboard for loading CSV data, configuring plot parameters,
and generating visualizations using matplotlib/plotly.

Quick Start
-----------
>>> from viz_table_ui import VizTableDashboard
>>> dashboard = VizTableDashboard(default_csv_path='data.csv')
>>> dashboard.display()

Or in Voila:
>>> # In notebook cell, run directly
>>> exec(open('example_voila_dashboard.ipynb').read())
"""

import pandas as pd
import ipyvuetify as v
import ipywidgets as widgets
from typing import Optional, List, Dict, Any
from IPython.display import display, clear_output
import traceback

from viztable.plots import plot_matplotlib, plot_seaborn, plot_hvplot, plot_hvplot_single, plot_by_unique_values

# Check package availability once at import time
_HVPLOT_AVAILABLE = False
_SEABORN_AVAILABLE = False
try:
    import hvplot.pandas  # noqa: F401
    _HVPLOT_AVAILABLE = True
except ImportError:
    pass
try:
    import seaborn  # noqa: F401
    _SEABORN_AVAILABLE = True
except ImportError:
    pass


class VizTableDashboard:
    """
    Interactive dashboard for data visualization using ipyvuetify.
    
    Parameters:
    -----------
    default_csv_path : str
        Path to default CSV file to load on initialization
    """
    
    PLOT_PANEL_WIDTH = 900   # px width of the right plot panel
    TOTAL_HEIGHT     = 1100  # px total height shared by sidebar and right panel
    FILTER_CARD_H    = 80    # px approximate height of the filter card
    CARD_PADDING     = 16    # px interior padding of plot_card (pa-2 = 8px × 2)

    def __init__(self, default_csv_path: str):
        """Initialize dashboard with default CSV file."""
        self.df = None
        self.numeric_columns = []
        self.all_columns = []
        self.default_csv_path = default_csv_path
        
        # Load default CSV
        self._load_csv(default_csv_path)

        # Hidden widget used as JS→Python comm channel for container width
        self._width_receiver = widgets.IntText(value=0,
            layout=widgets.Layout(display='none'))

    def _load_csv(self, filepath: str) -> None:
        """Load CSV file and extract column information."""
        try:
            self.df = pd.read_csv(filepath)
            self.all_columns = list(self.df.columns)
            
            # Get numeric columns
            self.numeric_columns = self.df.select_dtypes(
                include=['number']
            ).columns.tolist()
            
        except Exception as e:
            print(f"Error loading CSV: {e}")
            self.df = None
            self.numeric_columns = []
            self.all_columns = []

    def _get_filtered_df(self):
        """Return self.df with all active column filters applied.

        Include filters are AND-ed: a row must satisfy all include conditions.
        Exclude filters are AND-ed as conditions: a row is dropped only if it
        matches ALL exclude conditions simultaneously (strict AND exclusion).
        Include and exclude results are then intersected.
        """
        if self.df is None:
            return None
        df = self.df

        # Include mask: row must match ALL include filters (AND)
        include_mask = pd.Series(True, index=df.index)
        # Exclude mask: row is dropped only if it matches ALL exclude filters (AND)
        exclude_match = pd.Series(True, index=df.index)
        has_exclude = False

        for row in self.filter_rows:
            col = row['col_select'].v_model
            selected = row['val_select'].v_model
            mode = row.get('mode_select') and row['mode_select'].v_model
            if col and col in df.columns and selected:
                match = df[col].astype(str).isin(selected)
                if mode is True:
                    exclude_match &= match  # AND: row must match ALL excludes to be dropped
                    has_exclude = True
                else:
                    include_mask &= match   # AND: row must match ALL includes to be kept

        if has_exclude:
            # Drop rows that satisfy ALL exclude conditions simultaneously
            include_mask &= ~exclude_match

        return df[include_mask]

    def _measure_panel_width(self):
        """Inject JS to measure the plot panel width and return it.
        Falls back to 900 if measurement fails or times out.
        """
        import time
        from IPython.display import display as ipy_display, Javascript

        self._width_receiver.value = 0

        # Target the plot output widget's DOM element by its model_id
        model_id = self.output_widget.model_id
        js = f'''
(function() {{
    var el = document.querySelector('[data-model-id="{model_id}"]');
    if (!el) el = document.querySelector('.widget-output');
    if (!el) el = document.body;
    var w = Math.round(el.getBoundingClientRect().width) || el.offsetWidth || 900;
    var kernel = (window.IPython && IPython.notebook && IPython.notebook.kernel)
                 || (window.Jupyter && Jupyter.notebook && Jupyter.notebook.kernel);
    if (kernel) {{
        kernel.execute("import ipywidgets as _w; [x for x in _w.Widget.widgets.values() if getattr(x, 'model_id','') == '{self._width_receiver.model_id}'][0].value = " + w);
    }}
}})();
'''
        ipy_display(Javascript(js))

        # Wait up to 1 second for the value to arrive
        deadline = time.time() + 1.0
        while time.time() < deadline:
            if self._width_receiver.value > 100:
                return self._width_receiver.value
            time.sleep(0.05)

        return 900  # fallback

    def build_ui(self):
        """Build the complete UI layout with left sidebar and right panel."""
        display(self._width_receiver)
        # Inject JS to measure right panel width and store in _width_receiver
        # Works in classic Jupyter; Voila uses the 950px fallback instead
        try:
            from IPython.display import Javascript
            mid = self._width_receiver.model_id
            js = f"""
(function() {{
  function measure() {{
    var el = document.querySelector('.widget-output') ||
             document.querySelector('.jp-OutputArea-output') ||
             document.body;
    var w = Math.round(el.getBoundingClientRect().width);
    if (w > 100) {{
      var kernel = (window.IPython && IPython.notebook && IPython.notebook.kernel);
      if (kernel) kernel.execute(
        "import ipywidgets as _w; next(x for x in _w.Widget.widgets.values() if getattr(x,'model_id','')=='{mid}').value=" + w
      );
    }}
  }}
  // Try immediately and after a short delay
  measure();
  setTimeout(measure, 500);
}})();
"""
            display(Javascript(js))
        except Exception:
            pass
        # Header (spans full width)
        header = self._build_header()
        
        # Left sidebar (30% width) - all controls
        left_sidebar = self._build_left_sidebar()
        
        # Right panel (70% width) - info + plot output
        right_panel = self._build_right_panel()
        
        # Main horizontal layout
        main_hbox = widgets.HBox(
            [left_sidebar, right_panel],
            layout=widgets.Layout(width='100%', height=f'{self.TOTAL_HEIGHT}px')
        )
        
        # Full layout with header on top
        main_vbox = widgets.VBox([header, main_hbox])
        
        return main_vbox
    
    def _info_text(self):
        """Return current file info string."""
        if self.df is not None:
            return f"📁 {self.default_csv_path} | 📊 {self.df.shape[0]} rows × {self.df.shape[1]} cols"
        return "📁 No file loaded"

    def _load_path(self, filepath):
        """Load a CSV from a server-side path and refresh all widgets."""
        import os
        filepath = filepath.strip()
        if not filepath:
            return
        if not os.path.isfile(filepath):
            self.header_info_widget.children = [f'❌ File not found: {filepath}']
            return
        try:
            self.df = pd.read_csv(filepath)
            self.default_csv_path = filepath
            self.all_columns = list(self.df.columns)
            self.numeric_columns = self.df.select_dtypes(include=['number']).columns.tolist()
        except Exception as e:
            self.header_info_widget.children = [f'❌ Error: {e}']
            return
        # Refresh header info
        self.header_info_widget.children = [self._info_text()]
        # Refresh all sidebar selects
        num_items = [{'text': c, 'value': c} for c in self.numeric_columns]
        all_items = [{'text': c, 'value': c} for c in self.all_columns]
        self.select_x.items = num_items;   self.select_x.v_model = None
        self.select_y.items = num_items;   self.select_y.v_model = None
        self.select_hue.items = all_items; self.select_hue.v_model = None
        self.select_split.items = all_items; self.select_split.v_model = None
        self.select_col.items = all_items; self.select_col.v_model = None
        self.select_row.items = all_items; self.select_row.v_model = None
        # Reset filters
        self.filter_rows.clear()
        self.filter_rows_box.children = []
        # Clear plot
        self.output_widget.clear_output()

    def _build_header(self):
        """Build header with file upload button and info line."""
        title = v.Subheader(
            children=['📊 Interactive Viz Table Dashboard'],
            class_='mb-1'
        )

        # Path text input pre-filled with current file
        self.path_input = widgets.Text(
            value=str(self.default_csv_path) if self.default_csv_path else '',
            placeholder='Enter server-side CSV path…',
            layout=widgets.Layout(width='480px')
        )

        btn_open = v.Btn(
            children=['Load'],
            small=True,
            outlined=True,
            color='primary',
            class_='ml-2'
        )

        def on_load(widget, event, data):
            self._load_path(self.path_input.value)

        def on_enter(change):
            # Also trigger on Enter key in the text field
            self._load_path(self.path_input.value)

        btn_open.on_event('click', on_load)
        self.path_input.on_submit(on_enter)

        self.header_info_widget = v.Html(
            tag='span',
            children=[self._info_text()],
            style_='font-size: 12px; vertical-align: middle;'
        )

        info_row = widgets.HBox(
            [self.path_input, btn_open, self.header_info_widget],
            layout=widgets.Layout(align_items='center')
        )

        return widgets.VBox([title, info_row])
    
    def _build_left_sidebar(self):
        """Build left sidebar (30% width) with all control fields."""
        # Create all control selectors
        self.select_x = v.Select(
            v_model=None,
            items=[{'text': col, 'value': col} for col in self.numeric_columns],
            label='X-axis (required)',
            outlined=True,
            dense=True,
            hide_details=True,
            class_='mb-1'
        )
        
        self.select_y = v.Select(
            v_model=None,
            items=[{'text': col, 'value': col} for col in self.numeric_columns],
            label='Y-axis (required)',
            outlined=True,
            dense=True,
            hide_details=True,
            class_='mb-1'
        )
        
        self.select_hue = v.Select(
            v_model=None,
            items=[{'text': col, 'value': col} for col in self.all_columns],
            label='Hue (optional)',
            outlined=True,
            dense=True,
            hide_details=True,
            clearable=True,
            class_='mb-1'
        )
        
        self.select_split = v.Select(
            v_model=None,
            items=[{'text': col, 'value': col} for col in self.all_columns],
            label='Split (optional)',
            outlined=True,
            dense=True,
            hide_details=True,
            clearable=True,
            class_='mb-1'
        )
        
        self.select_col = v.Select(
            v_model=None,
            items=[{'text': col, 'value': col} for col in self.all_columns],
            label='Col Facet (optional)',
            outlined=True,
            dense=True,
            hide_details=True,
            clearable=True,
            class_='mb-1'
        )
        
        self.select_row = v.Select(
            v_model=None,
            items=[{'text': col, 'value': col} for col in self.all_columns],
            label='Row Facet (optional)',
            outlined=True,
            dense=True,
            hide_details=True,
            clearable=True,
            class_='mb-1'
        )
        
        # Plot types available per backend
        _KINDS_BY_BACKEND = {
            'hvplot':        [
                {'text': 'Scatter',   'value': 'scatter'},
                {'text': 'Line',      'value': 'line'},
                {'text': 'Bar',       'value': 'bar'},
                {'text': 'Box',       'value': 'box'},
                {'text': 'Violin',    'value': 'violin'},
                {'text': 'Histogram', 'value': 'hist'},
                {'text': 'KDE',       'value': 'kde'},
            ],
            'hvplot_single': [
                {'text': 'Scatter',   'value': 'scatter'},
                {'text': 'Line',      'value': 'line'},
                {'text': 'Bar',       'value': 'bar'},
                {'text': 'Box',       'value': 'box'},
                {'text': 'Violin',    'value': 'violin'},
                {'text': 'Histogram', 'value': 'hist'},
                {'text': 'KDE',       'value': 'kde'},
            ],
            'seaborn':       [
                {'text': 'Scatter',   'value': 'scatter'},
                {'text': 'Line',      'value': 'line'},
                {'text': 'Bar',       'value': 'bar'},
                {'text': 'Point',     'value': 'point'},
                {'text': 'Strip',     'value': 'strip'},
                {'text': 'Swarm',     'value': 'swarm'},
                {'text': 'Box',       'value': 'box'},
                {'text': 'Violin',    'value': 'violin'},
                {'text': 'Histogram', 'value': 'hist'},
                {'text': 'KDE',       'value': 'kde'},
            ],
            'matplotlib':    [
                {'text': 'Scatter',   'value': 'scatter'},
                {'text': 'Line',      'value': 'line'},
                {'text': 'Bar',       'value': 'bar'},
            ],
        }

        # Build backend list from available packages only
        _backend_items = []
        if _HVPLOT_AVAILABLE:
            _backend_items.append({'text': 'hvplot (grid)', 'value': 'hvplot'})
            _backend_items.append({'text': 'hvplot (single)',      'value': 'hvplot_single'})
        if _SEABORN_AVAILABLE:
            _backend_items.append({'text': 'seaborn',              'value': 'seaborn'})
        _backend_items.append({'text': 'matplotlib',               'value': 'matplotlib'})

        _default_backend = _backend_items[0]['value']

        self.select_backend = v.Select(
            v_model=_default_backend,
            items=_backend_items,
            label='Backend',
            outlined=True,
            hide_details=True,
            class_='mt-4 mb-3'
        )

        self.select_kind = v.Select(
            v_model=_KINDS_BY_BACKEND[_default_backend][0]['value'],
            items=_KINDS_BY_BACKEND[_default_backend],
            label='Plot Type',
            outlined=True,
            hide_details=True,
            class_='mt-4 mb-3'
        )

        # When backend changes, update available plot types
        def _on_backend_change(change):
            new_backend = change.get('new', _default_backend)
            new_items = _KINDS_BY_BACKEND.get(new_backend,
                                               _KINDS_BY_BACKEND['matplotlib'])
            self.select_kind.items = new_items
            # Keep current kind if still valid, else reset to first
            current = self.select_kind.v_model
            if not any(i['value'] == current for i in new_items):
                self.select_kind.v_model = new_items[0]['value']

        self.select_backend.observe(_on_backend_change, names='v_model')

        self.switch_sharey = v.Switch(
            v_model=False,
            label='Shared Y Axis',
            dense=True,
            class_='mt-1 mb-2'
        )
        
        # Action buttons
        btn_load = v.Btn(
            children=['Load Plot'],
            color='primary',
            small=True,
            block=True,
            class_='mb-1'
        )
        
        btn_reset = v.Btn(
            children=['Reset'],
            outlined=True,
            small=True,
            block=True
        )
        
        btn_load.on_event('click', self._on_load_plot)
        btn_reset.on_event('click', self._on_reset)
        
        # Stack all controls vertically in a scrollable container
        controls = widgets.VBox([
            v.Html(tag='div', children=['Plot Controls'],
                   class_='caption grey--text text--darken-1 mt-1 mb-0'),
            self.select_x,
            self.select_y,
            v.Divider(class_='my-1'),
            v.Html(tag='div', children=['Grouping'],
                   class_='caption grey--text text--darken-1 mt-1 mb-0'),
            self.select_hue,
            self.select_split,
            v.Divider(class_='my-1'),
            v.Html(tag='div', children=['Faceting'],
                   class_='caption grey--text text--darken-1 mt-1 mb-0'),
            self.select_col,
            self.select_row,
            v.Divider(class_='my-1'),
            v.Html(tag='div', children=['Visualization'],
                   class_='caption grey--text text--darken-1 mt-1 mb-0'),
            self.select_backend,
            self.select_kind,
            self.switch_sharey,
            v.Divider(class_='my-2'),
            btn_load,
            btn_reset,
        ])
        
        # Return with 30% width layout with proper scrolling
        controls.layout = widgets.Layout(width='100%')
        return widgets.Box(
            [controls],
            layout=widgets.Layout(
                width='200px',
                height=f'{self.TOTAL_HEIGHT}px',
                border='1px solid #ddd',
                padding='6px',
                overflow_y='auto'
            )
        )
    
    def _build_right_panel(self):
        """Build right panel (70% width) with filter card above plot."""
        # Filter card at top
        filter_card = self._build_filter_card()

        # Derive interior dimensions from class constants.
        plot_area_height = self.TOTAL_HEIGHT - self.FILTER_CARD_H
        plot_inner_height = plot_area_height - self.CARD_PADDING
        plot_inner_width = self.PLOT_PANEL_WIDTH - self.CARD_PADDING

        # Plot output widget — constrained to the plot card interior
        self.output_widget = widgets.Output(
            layout=widgets.Layout(
                width=f'{plot_inner_width}px',
                max_width=f'{plot_inner_width}px',
                overflow_x='auto',
                overflow_y='auto',
            )
        )
        plot_scroll = widgets.Box(
            [self.output_widget],
            layout=widgets.Layout(
                width=f'{plot_inner_width}px',
                max_width=f'{plot_inner_width}px',
                height=f'{plot_inner_height}px',
                max_height=f'{plot_inner_height}px',
                overflow_y='auto',
                overflow_x='auto',
            )
        )

        plot_card = v.Card(
            children=[plot_scroll],
            class_='pa-2',
            style_=(
                f'height: {plot_area_height}px; '
                f'max-height: {plot_area_height}px; '
                f'width: {self.PLOT_PANEL_WIDTH}px; '
                'display: flex; flex-direction: column; min-height: 0; overflow: hidden;'
            )
        )

        # Stack filter above plot
        right_panel = widgets.VBox(
            [filter_card, plot_card],
            layout=widgets.Layout(
                width=f'{self.PLOT_PANEL_WIDTH}px',
                height=f'{self.TOTAL_HEIGHT}px',
                overflow_y='hidden'
            )
        )
        return right_panel
    
    def _build_info_card(self):
        """Build info card showing selected parameters and data info."""
        info_text = [
            v.ListItem(children=[
                v.ListItemContent(children=[
                    v.ListItemTitle(children=[f"📁 File: {self.default_csv_path}"]),
                    v.ListItemSubtitle(children=[f"Size: {self.df.shape[0]} rows × {self.df.shape[1]} columns"])
                ])
            ]),
        ]
        
        card = v.Card(
            children=[
                v.CardTitle(children=['📊 Data Information']),
                v.CardText(children=[
                    v.List(children=info_text, dense=True)
                ])
            ],
            class_='pa-3'
        )
        
        return card

    def _update_filter_summary(self):
        """Rebuild the plain-English filter summary line."""
        parts_include = []
        parts_exclude = []
        for row in self.filter_rows:
            col = row['col_select'].v_model
            selected = row['val_select'].v_model
            is_exclude = row['mode_select'].v_model
            if not col or not selected:
                continue
            vals = ', '.join(selected[:3])
            if len(selected) > 3:
                vals += f' (+{len(selected)-3} more)'
            if is_exclude:
                parts_exclude.append(f'{col} = [{vals}]')
            else:
                parts_include.append(f'{col} = [{vals}]')

        lines = []
        if parts_include:
            lines.append('Keep: ' + ' AND '.join(parts_include))
        if parts_exclude:
            lines.append('Drop rows where ALL: ' + ' AND '.join(parts_exclude))
        if not lines:
            text = 'No filters active — showing all rows.'
        else:
            text = '  |  '.join(lines)

        self.filter_summary_widget.children = [text]

    def _make_filter_row(self):
        """Create one col+val filter row dict and return it."""
        col_select = v.Select(
            v_model=None,
            items=[{'text': c, 'value': c} for c in self.all_columns],
            label='Column',
            outlined=True,
            dense=True,
            hide_details=True,
            clearable=True,
            class_='mb-1'
        )
        val_select = v.Select(
            v_model=[],
            items=[],
            label='Include values',
            outlined=True,
            dense=True,
            hide_details=True,
            multiple=True,
            chips=True,
            small_chips=True,
            clearable=True,
            class_='mb-1',
            style_='display: none;'
        )
        mode_select = v.Switch(
            v_model=False,
            label='Exclude',
            dense=True,
            hide_details=True,
            class_='mx-1 mt-0 mb-0',
            style_='display: none;'
        )
        remove_btn = v.Btn(
            children=['✕'],
            icon=True,
            x_small=True,
            color='grey',
            class_='ml-1 mt-1'
        )
        row_box = widgets.VBox(
            [widgets.HBox([col_select, mode_select, val_select, remove_btn],
                          layout=widgets.Layout(align_items='center',
                                                flex_flow='row wrap'))],
            layout=widgets.Layout(margin='0px', padding='0px')
        )
        row = {'col_select': col_select, 'val_select': val_select,
               'mode_select': mode_select, 'remove_btn': remove_btn,
               'row_box': row_box}

        def on_col_change(change, r=row):
            col = change.get('new')
            if not col or self.df is None or col not in self.df.columns:
                r['val_select'].items = []
                r['val_select'].v_model = []
                r['val_select'].style_ = 'display: none;'
                r['mode_select'].style_ = 'display: none;'
                self._update_filter_summary()
                return
            unique_vals = sorted(self.df[col].dropna().unique(), key=str)
            str_vals = [str(v) for v in unique_vals]
            r['val_select'].items = [{'text': s, 'value': s} for s in str_vals]
            r['val_select'].v_model = str_vals
            r['val_select'].style_ = ''
            r['mode_select'].style_ = ''
            self._update_filter_summary()

        col_select.observe(on_col_change, names='v_model')

        def on_mode_change(change, r=row):
            is_exclude = change.get('new', False)
            r['val_select'].label = 'Exclude values' if is_exclude else 'Include values'
            self._update_filter_summary()

        mode_select.observe(on_mode_change, names='v_model')

        def on_val_change(change, r=row):
            self._update_filter_summary()

        val_select.observe(on_val_change, names='v_model')

        def on_remove(widget, event, data, r=row):
            if r in self.filter_rows:
                self.filter_rows.remove(r)
            self.filter_rows_box.children = [r['row_box'] for r in self.filter_rows]
            self._update_filter_summary()

        remove_btn.on_event('click', on_remove)
        return row

    def _build_filter_card(self):
        """Build multi-column filter card (no preview table)."""
        self.filter_rows = []

        btn_add = v.Btn(
            children=['＋ Add Filter'],
            small=True,
            outlined=True,
            color='primary',
            class_='mt-1'
        )

        self.filter_rows_box = widgets.VBox(
            [],
            layout=widgets.Layout(margin='0px', padding='0px')
        )

        self.filter_summary_widget = v.Html(
            tag='div',
            children=['No filters active — showing all rows.'],
            class_='caption grey--text px-2',
            style_='flex: 1; overflow: hidden; white-space: nowrap; text-overflow: ellipsis;'
        )

        def on_add(widget, event, data):
            row = self._make_filter_row()
            self.filter_rows.append(row)
            self.filter_rows_box.children = [r['row_box'] for r in self.filter_rows]
            self._update_filter_summary()

        btn_add.on_event('click', on_add)

        card = v.Card(
            children=[
                v.CardTitle(
                    children=['🔍 Data Filters', self.filter_summary_widget, btn_add],
                    class_='d-flex align-center py-1',
                    style_='font-size: 13px; min-height: 0;'
                ),
                self.filter_rows_box,
            ],
            class_='pa-1 mb-1',
            style_='height: auto;'
        )

        return card

    def _build_data_preview(self):
        """Build data preview table section."""
        preview_data = self.df.head(10).to_dict('records')
        
        table = v.DataTable(
            headers=[{'text': col, 'value': col} for col in self.df.columns],
            items=preview_data,
            dense=True
        )
        
        card = v.Card(
            children=[
                v.CardTitle(children=['Data Preview (first 10 rows)']),
                v.CardText(children=[table])
            ],
            class_='mb-3'
        )
        
        return card
    
    def _build_config_section(self):
        """Build plot configuration cards (DEPRECATED - using left sidebar instead)."""
        # This method is no longer used but kept for backward compatibility
        return widgets.VBox()
    
    def _validate_plot_params(self):
        """Validate that required plot parameters are set."""
        if not self.select_x.v_model:
            return {'valid': False, 'error': 'X-axis column is required'}
        if not self.select_y.v_model:
            return {'valid': False, 'error': 'Y-axis column is required'}
        if self.select_x.v_model not in self.df.columns:
            return {'valid': False, 'error': f'X column "{self.select_x.v_model}" not found'}
        if self.select_y.v_model not in self.df.columns:
            return {'valid': False, 'error': f'Y column "{self.select_y.v_model}" not found'}
        
        return {'valid': True}
    
    def _get_plot_kwargs(self):
        """Build kwargs for plot function from UI selections."""
        kwargs = {
            'x': self.select_x.v_model,
            'y': self.select_y.v_model,
            'kind': self.select_kind.v_model,
            'sharey': self.switch_sharey.v_model,
        }
        
        # Add optional parameters if selected
        if self.select_hue.v_model:
            kwargs['hue'] = self.select_hue.v_model
        if self.select_col.v_model:
            kwargs['col'] = self.select_col.v_model
        if self.select_row.v_model:
            kwargs['row'] = self.select_row.v_model
        if self.select_split.v_model:
            kwargs['split'] = self.select_split.v_model

        return kwargs
    
    def _on_load_plot(self, widget, event, data):
        """Handle Load Plot button click."""
        # Validate inputs
        validation = self._validate_plot_params()
        if not validation['valid']:
            self._show_error(validation['error'])
            return
        
        # Generate plot
        try:
            self.output_widget.clear_output(wait=True)
            
            with self.output_widget:
                import matplotlib.pyplot as plt
                kwargs = self._get_plot_kwargs()
                
                df_filtered = self._get_filtered_df()
                if df_filtered is None:
                    return

                def _hv_to_html(plot_obj):
                    """Render a panel/holoviews plot to HTML for display in Output widget."""
                    import panel as _pn, io
                    from IPython.display import HTML
                    buf = io.StringIO()
                    _pn.panel(plot_obj).save(buf, embed=True, resources='cdn')
                    return HTML(buf.getvalue())

                backend = self.select_backend.v_model
                split = kwargs.pop('split', None)
                plot_kwargs = kwargs  # remaining kwargs for plot functions

                # Measure panel width once for all plots
                panel_w = self._measure_panel_width()

                # Derive a matplotlib figsize that fits within the plot output area (at 100 DPI).
                _mpl_dpi = 100
                _mpl_w_in = max(2.0, (panel_w - self.CARD_PADDING) / _mpl_dpi)
                _mpl_h_in = max(2.0, (self.TOTAL_HEIGHT - self.FILTER_CARD_H - self.CARD_PADDING) / _mpl_dpi)
                _mpl_figsize = (_mpl_w_in, min(_mpl_h_in, _mpl_w_in * 0.7))

                def _do_plot(data, **kw):
                    """Dispatch to the selected backend, falling back as needed."""
                    if backend in ('hvplot', 'hvplot_single'):
                        if backend == 'hvplot':
                            p = plot_hvplot(data, panel_width=panel_w, **kw)
                        else:
                            p = plot_hvplot_single(data, panel_width=panel_w, **kw)
                        display(_hv_to_html(p))
                    elif backend == 'seaborn':
                        plot_seaborn(data, **kw)
                        for fig_num in plt.get_fignums():
                            fig = plt.figure(fig_num)
                            fig.set_size_inches(_mpl_figsize)
                            display(fig)
                        plt.close('all')
                    else:
                        plot_matplotlib(data, figsize=_mpl_figsize, **kw)
                        for fig_num in plt.get_fignums():
                            display(plt.figure(fig_num))
                        plt.close('all')

                if split and split in df_filtered.columns:
                    tabs_widget = self._build_split_tabs(
                        df_filtered, split, plot_kwargs, _do_plot
                    )
                    display(tabs_widget)
                else:
                    _do_plot(df_filtered, **plot_kwargs)
            
        except Exception as e:
            self._show_error(f"Error generating plot: {str(e)}\n{traceback.format_exc()}")
    
    def _on_reset(self, widget, event, data):
        """Handle Reset button click."""
        self.select_x.v_model = None
        self.select_y.v_model = None
        self.select_hue.v_model = None
        self.select_col.v_model = None
        self.select_row.v_model = None
        self.select_kind.v_model = 'scatter'
        self.select_backend.v_model = self.select_backend.items[0]['value']
        self.switch_sharey.v_model = False
        self.filter_rows.clear()
        self.filter_rows_box.children = []
        self._update_filter_summary()
        self.output_widget.clear_output()
    
    def _show_error(self, message: str):
        """Display error message in output widget."""
        self.output_widget.clear_output(wait=True)
        with self.output_widget:
            alert = v.Alert(
                children=[message],
                type='error',
                dismissible=True,
                class_='mb-4'
            )
            display(alert)
    
    def _build_split_tabs(self, df_filtered, split, plot_kwargs, _do_plot):
        """
        Render one plot per unique split value and return a v.Tabs layout.

        Parameters
        ----------
        df_filtered : pd.DataFrame
            Already-filtered dataframe.
        split : str
            Column name to split on.
        plot_kwargs : dict
            kwargs forwarded to _do_plot (x, y, kind, hue, col, row, sharey …).
        _do_plot : callable
            The inner _do_plot closure from _on_load_plot (handles backend dispatch).

        Returns
        -------
        ipyvuetify widget
            A v.Tabs layout ready to be displayed.
        """
        unique_values = df_filtered[split].unique()

        if len(unique_values) == 0:
            out = widgets.Output()
            with out:
                print(f"No data: split column '{split}' has no unique values after filtering.")
            return out

        tab_headers = []
        tab_items = []

        for value in unique_values:
            label = f"{split}: {value}"
            subset = df_filtered[df_filtered[split] == value].copy()

            # Render the plot into an Output widget
            out = widgets.Output()
            with out:
                try:
                    _do_plot(subset, **plot_kwargs)
                except Exception:
                    print(f"Error plotting {label}:\n{traceback.format_exc()}")

            tab_headers.append(v.Tab(children=[label]))
            tab_items.append(v.TabItem(children=[out]))

        tabs = v.Tabs(
            v_model=0,
            children=tab_headers + tab_items,
            color='primary',
            slider_color='primary',
        )

        return tabs

    def display(self):
        """Display the dashboard."""
        ui = self.build_ui()
        display(ui)
