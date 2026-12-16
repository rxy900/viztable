
import pandas as pd
import polars as pl
import ipyvuetify as v
import ipywidgets as widgets
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from IPython.display import display, clear_output
import json
import traceback

def _polars_to_pandas(df: pl.DataFrame) -> pd.DataFrame:
    try:
        return df.to_pandas()
    except ImportError:
        import io
        buf = io.BytesIO()
        df.write_csv(buf)
        buf.seek(0)
        return pd.read_csv(buf)

from viztable.plots import plot_matplotlib, plot_seaborn, plot_hvplot, plot_hvplot_single, plot_by_unique_values
from viztable.fltable import GridTable

_POLARS_NUMERIC = (
    pl.Int8, pl.Int16, pl.Int32, pl.Int64,
    pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
    pl.Float32, pl.Float64,
)

KINDS_BY_BACKEND = {
    'hvplot_single': [
        {'text': 'Line',         'value': 'line'},
        {'text': 'Line+Marker',  'value': 'line_marker'},
        {'text': 'Scatter',      'value': 'scatter'},
        {'text': 'Bar',          'value': 'bar'},
    ],
    'seaborn':       [
        {'text': 'Line',         'value': 'line'},
        {'text': 'Line+Marker',  'value': 'line_marker'},
        {'text': 'Scatter',      'value': 'scatter'},
        {'text': 'Bar',          'value': 'bar'},
        {'text': 'Point',        'value': 'point'},
        {'text': 'Strip',        'value': 'strip'},
        {'text': 'Swarm',        'value': 'swarm'},
        {'text': 'Box',          'value': 'box'},
        {'text': 'Violin',       'value': 'violin'},
        {'text': 'Histogram',    'value': 'hist'},
        {'text': 'KDE',          'value': 'kde'},
    ],
    'matplotlib':    [
        {'text': 'Line',         'value': 'line'},
        {'text': 'Line+Marker',  'value': 'line_marker'},
        {'text': 'Scatter',      'value': 'scatter'},
        {'text': 'Bar',          'value': 'bar'},
    ],
}

def kinds_for_backend(backend: str) -> list:
    items = KINDS_BY_BACKEND.get(backend, KINDS_BY_BACKEND['matplotlib'])
    return [i['value'] for i in items]

def _display_mpl_figure(fig) -> None:
    import io
    from IPython.display import Image
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=fig.dpi)
    buf.seek(0)
    display(Image(data=buf.read(), format='png'))
    buf.close()

_HVPLOT_AVAILABLE = False
_SEABORN_AVAILABLE = False
try:
    import hvplot.pandas
    _HVPLOT_AVAILABLE = True
except ImportError:
    pass
try:
    import seaborn
    _SEABORN_AVAILABLE = True
except ImportError:
    pass

class VizTableDashboard:
    
    SIDEBAR_WIDTH    = 300
    PLOT_PANEL_WIDTH = 1190
    TOTAL_HEIGHT     = 1080
    FILTER_CARD_H    = 80
    CARD_PADDING     = 16
    HEADER_HEIGHT    = 40
    PREVIEW_ROWS     = 10000

    def __init__(self,
                 df: Optional[Union[pd.DataFrame, pl.DataFrame]] = None,
                 default_csv_path: Optional[str] = None,
                 llm=None,
                 x: Optional[str] = None,
                 y: Optional[str] = None,
                 hue: Optional[str] = None,
                 col: Optional[str] = None,
                 row: Optional[str] = None,
                 split: Optional[str] = None,
                 kind: str = 'line',
                 backend: Optional[str] = None,
                 sharey: bool = False,
                 dfagent=None,
                 metadata=None,
                 query_mode: str = 'auto',
                 context_rows: Optional[int] = None,
                 context_budget: Optional[int] = None):
        if df is None and default_csv_path is None:
            pass

        self.df = None
        self.numeric_columns = []
        self.all_columns = []
        self.default_csv_path = default_csv_path
        self._llm = llm
        self._dfagent = dfagent
        if query_mode not in ('auto', 'compute', 'direct'):
            raise ValueError(
                f"query_mode must be 'auto', 'compute', or 'direct'; got {query_mode!r}"
            )
        self._query_mode = query_mode
        self._context_rows = context_rows
        self._context_budget = context_budget
        self._metadata = self._load_metadata(metadata)
        self._csv_load_info: dict = {}
        self._ai_enabled = (llm is not None) or (dfagent is not None)

        self._default_x       = x
        self._default_y       = y
        self._default_hue     = hue
        self._default_col     = col
        self._default_row     = row
        self._default_split   = split
        self._default_kind    = kind
        self._default_backend = backend
        self._default_sharey  = sharey

        self._last_figures: list = []
        if df is not None:
            self._load_df(df)
        elif default_csv_path is not None:
            self._load_csv(default_csv_path)

        self._width_receiver = widgets.IntText(value=0,
            layout=widgets.Layout(display='none'))
        self._cached_panel_width: int = 0

        def _on_width_received(change):
            w = change['new']
            if w > 100:
                self._cached_panel_width = w

        self._width_receiver.observe(_on_width_received, names='value')

        _table_h = max(200, self.TOTAL_HEIGHT - 100)
        _ft_df = pd.DataFrame() if self.df is None else self.df
        self._ft = GridTable(_ft_df, table_height=f'{_table_h}px')

    def _load_csv(self, filepath: str) -> None:
        try:
            from viztable.csvio import read_csv_smart
            self.df, self._csv_load_info = read_csv_smart(
                filepath, return_info=True
            )
            self._extract_columns()
        except Exception as e:
            print(f"Error loading CSV: {e}")
            self.df = None
            self.numeric_columns = []
            self.all_columns = []

    def _load_df(self, df: Union[pd.DataFrame, pl.DataFrame]) -> None:
        if isinstance(df, pd.DataFrame):
            self.df = pl.from_pandas(df)
        else:
            self.df = df
        self._extract_columns()
        try:
            from viztable.llm.semantics import clear_cache
            clear_cache()
        except Exception:
            pass

    @staticmethod
    def _load_metadata(metadata) -> "pd.DataFrame | None":
        if metadata is None:
            return None
        if isinstance(metadata, (str, Path)):
            p = Path(metadata)
            if p.exists():
                return pd.read_csv(p)
            return None
        if isinstance(metadata, pd.DataFrame):
            return metadata
        if isinstance(metadata, dict):
            return pd.DataFrame([
                {'column': k, 'description': v} for k, v in metadata.items()
            ])
        return None

    def _metadata_context(self) -> str:
        if self._metadata is None or self._metadata.empty:
            return ''

        lines = ['## Column Metadata (codebook)\n']
        for _, row in self._metadata.iterrows():
            parts = []
            col = row.get('column', row.iloc[0]) if 'column' in self._metadata.columns else row.iloc[0]
            parts.append(f'**{col}**')
            for field in ('title', 'description', 'unit', 'source'):
                val = row.get(field, '')
                if pd.notna(val) and str(val).strip():
                    parts.append(f'{field}: {val}')
            lines.append('  - ' + ' | '.join(parts))
        return '\n'.join(lines)

    def _extract_columns(self) -> None:
        self.all_columns = self.df.columns
        self.numeric_columns = [
            name for name, dtype in zip(self.df.columns, self.df.dtypes)
            if isinstance(dtype, _POLARS_NUMERIC)
        ]

    MAX_TABLE_CELLS = 100_000

    @property
    def _is_preview(self) -> bool:
        if self.df is None:
            return False
        return self.df.shape[0] > self._effective_preview_rows

    @property
    def _effective_preview_rows(self) -> int:
        if self.df is None:
            return self.PREVIEW_ROWS
        ncols = max(1, self.df.shape[1])
        adaptive = self.MAX_TABLE_CELLS // ncols
        return min(self.PREVIEW_ROWS, max(200, adaptive))

    def _filtered_full_df(self) -> "pd.DataFrame | None":
        if self.df is None:
            return None
        df_out = self._ft.filtered_df
        if df_out is None or df_out.shape[0] == 0:
            return None
        return df_out

    def _get_filtered_df(self):
        if self.df is None:
            return None

        include_expr = pl.lit(True)
        exclude_expr = pl.lit(True)
        has_exclude = False

        for row in self.filter_rows:
            col = row['col_select'].v_model
            selected = row['val_select'].v_model
            mode = row.get('mode_select') and row['mode_select'].v_model
            if col and col in self.df.columns and selected:
                match_expr = pl.col(col).cast(pl.String).is_in(selected)
                if mode is True:
                    exclude_expr = exclude_expr & match_expr
                    has_exclude = True
                else:
                    include_expr = include_expr & match_expr

        if has_exclude:
            include_expr = include_expr & ~exclude_expr

        return self.df.filter(include_expr)

    def _measure_panel_width(self):
        from IPython.display import display as ipy_display, Javascript

        self._width_receiver.value = 0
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
        try:
            ipy_display(Javascript(js))
        except Exception:
            pass

        cached = getattr(self, '_cached_panel_width', 0)
        return cached if cached > 100 else self.PLOT_PANEL_WIDTH

    def build_ui(self):
        display(self._width_receiver)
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
        from viztable import __version__
        title_bar = v.Html(
            tag='div',
            children=[
                v.Html(tag='span', children=['VizTable'],
                       style_='font-weight: bold; font-size: 16px; color: #1565c0;'),
                v.Html(tag='span', children=[f'  v{__version__}'],
                       style_='font-size: 12px; color: #757575; margin-left: 4px;'),
            ],
            style_='padding: 4px 8px; border-bottom: 1px solid #e0e0e0; margin-bottom: 4px;',
        )

        header = self._build_header()
        
        left_sidebar = self._build_left_sidebar()
        
        right_panel = self._build_right_panel()
        
        main_hbox = widgets.HBox(
            [left_sidebar, right_panel],
            layout=widgets.Layout(
                width='100%',
                height=f'{self.TOTAL_HEIGHT}px',
                flex_flow='row nowrap',
                flex='0 0 auto',
            )
        )

        outer_layout = widgets.Layout(
            width='100%',
            height='100%',
        )
        outer_layout.overflow = 'hidden'
        main_vbox = widgets.VBox([title_bar, header, main_hbox], layout=outer_layout)

        return main_vbox
    
    def _info_text(self):
        if self.df is None:
            return "📁 No data loaded"

        text = f"📊 {self.df.shape[0]} rows × {self.df.shape[1]} cols"

        info = getattr(self, '_csv_load_info', None) or {}
        notes = []
        sep = info.get('separator', ',')
        if sep != ',':
            notes.append(
                {'\t': 'tab', ';': 'semicolon', '|': 'pipe'}.get(sep, repr(sep))
                + '-separated'
            )
        if info.get('dropped_columns'):
            notes.append('index col dropped')
        if info.get('derived_columns'):
            notes.append('+' + ', '.join(info['derived_columns'].values()))
        if notes:
            text += '  (' + ' · '.join(notes) + ')'
        return text

    def _load_path(self, filepath):
        import os
        filepath = str(filepath).strip()
        if not filepath:
            return
        if not os.path.isfile(filepath):
            self.header_info_widget.children = [f'❌ File not found: {filepath}']
            return
        try:
            from viztable.csvio import read_csv_smart
            self.df, self._csv_load_info = read_csv_smart(
                filepath, return_info=True
            )
            self.default_csv_path = filepath
            self._extract_columns()
        except Exception as e:
            self.header_info_widget.children = [f'❌ Error: {e}']
            return
        self.header_info_widget.children = [self._info_text()]
        num_items = [{'text': c, 'value': c} for c in self.numeric_columns]
        all_items = [{'text': c, 'value': c} for c in self.all_columns]
        self.select_x.items = num_items;   self.select_x.v_model = None
        self.select_y.items = num_items;   self.select_y.v_model = None
        self.select_hue.items = all_items; self.select_hue.v_model = None
        self.select_split.items = all_items; self.select_split.v_model = None
        self.select_col.items = all_items; self.select_col.v_model = None
        self.select_row.items = all_items; self.select_row.v_model = None
        self.filter_rows.clear()
        self.filter_rows_box.children = []
        self._ft.reload_df(self.df if self.df is not None else pd.DataFrame())
        self.output_widget.clear_output()

    def _build_header(self):
        self.path_input = widgets.Text(
            value=str(self.default_csv_path) if self.default_csv_path else '',
            placeholder='Enter server-side CSV path…',
            continuous_update=False,
            layout=widgets.Layout(width='480px')
        )

        btn_open = v.Btn(
            children=['Load'],
            small=True,
            outlined=True,
            color='primary',
            class_='ml-2'
        )

        btn_browse = v.Btn(
            children=[v.Icon(small=True, left=True, children=['mdi-folder-open']),
                      'Browse'],
            small=True,
            outlined=True,
            color='secondary',
            class_='ml-1',
        )

        def on_load(widget, event, data):
            self._load_path(self.path_input.value)

        def on_enter(change):
            self._load_path(self.path_input.value)

        btn_open.on_event('click', on_load)
        self.path_input.observe(on_enter, names='value')

        import os
        from ipyfilechooser import FileChooser

        start_path = os.path.dirname(self.path_input.value) if self.path_input.value else os.getcwd()
        self.file_chooser = FileChooser(
            path=start_path,
            filter_pattern=['*.csv', '*.tsv', '*.txt'],
            title='',
            show_hidden=False,
            layout=widgets.Layout(width='100%'),
        )
        self._file_chooser_box = widgets.VBox(
            [self.file_chooser],
            layout=widgets.Layout(display='none', width='100%'),
        )

        def _on_file_chosen(chooser):
            path = chooser.selected
            if path and os.path.isfile(path):
                self.path_input.value = path
                self._load_path(path)
                self._file_chooser_box.layout.display = 'none'

        self.file_chooser.register_callback(_on_file_chosen)

        def _toggle_chooser(widget, event, data):
            if self._file_chooser_box.layout.display == 'none':
                self._file_chooser_box.layout.display = ''
            else:
                self._file_chooser_box.layout.display = 'none'

        btn_browse.on_event('click', _toggle_chooser)

        btn_metadata = v.Btn(
            children=[v.Icon(small=True, left=True, children=['mdi-book-open-variant']),
                      'Metadata'],
            small=True, outlined=True, color='grey darken-1', class_='ml-1',
        )

        self.metadata_chooser = FileChooser(
            path=start_path,
            filter_pattern=['*.csv', '*.tsv', '*.json', '*.txt'],
            title='',
            show_hidden=False,
            layout=widgets.Layout(width='100%'),
        )
        self._metadata_chooser_box = widgets.VBox(
            [self.metadata_chooser],
            layout=widgets.Layout(display='none', width='100%'),
        )

        def _on_metadata_chosen(chooser):
            path = chooser.selected
            if path and os.path.isfile(path):
                self._metadata = self._load_metadata(path)
                self._metadata_chooser_box.layout.display = 'none'
                if self._metadata is not None:
                    self.header_info_widget.children = [
                        self._info_text() + f'  📖 metadata: {os.path.basename(path)}'
                    ]

        self.metadata_chooser.register_callback(_on_metadata_chosen)

        def _toggle_metadata(widget, event, data):
            if self._metadata_chooser_box.layout.display == 'none':
                self._metadata_chooser_box.layout.display = ''
            else:
                self._metadata_chooser_box.layout.display = 'none'

        btn_metadata.on_event('click', _toggle_metadata)

        self.header_info_widget = v.Html(
            tag='span',
            children=[self._info_text()],
            style_='font-size: 12px; vertical-align: middle;'
        )

        input_row = widgets.HBox(
            [self.path_input, btn_open, btn_browse, btn_metadata, self.header_info_widget],
            layout=widgets.Layout(align_items='center')
        )

        return widgets.VBox([input_row, self._file_chooser_box, self._metadata_chooser_box])
    
    def _build_left_sidebar(self):
        self.select_x = v.Select(
            v_model=None,
            items=[{'text': col, 'value': col} for col in self.numeric_columns],
            label='X-axis (required)',
            outlined=True,
            hide_details=True,
            class_='mt-2 mb-2'
        )
        
        self.select_y = v.Select(
            v_model=None,
            items=[{'text': col, 'value': col} for col in self.numeric_columns],
            label='Y-axis (required)',
            outlined=True,
            hide_details=True,
            class_='mt-2 mb-2'
        )
        
        self.select_hue = v.Select(
            v_model=None,
            items=[{'text': col, 'value': col} for col in self.all_columns],
            label='Hue (optional)',
            outlined=True,
            hide_details=True,
            clearable=True,
            class_='mt-2 mb-2'
        )
        
        self.select_split = v.Select(
            v_model=None,
            items=[{'text': col, 'value': col} for col in self.all_columns],
            label='Split (optional)',
            outlined=True,
            hide_details=True,
            clearable=True,
            class_='mt-2 mb-2'
        )
        
        self.select_col = v.Select(
            v_model=None,
            items=[{'text': col, 'value': col} for col in self.all_columns],
            label='Col Facet (optional)',
            outlined=True,
            hide_details=True,
            clearable=True,
            class_='mt-2 mb-2'
        )
        
        self.select_row = v.Select(
            v_model=None,
            items=[{'text': col, 'value': col} for col in self.all_columns],
            label='Row Facet (optional)',
            outlined=True,
            hide_details=True,
            clearable=True,
            class_='mt-2 mb-2'
        )
        
        _KINDS_BY_BACKEND = KINDS_BY_BACKEND

        _backend_items = []
        if _HVPLOT_AVAILABLE:
            _backend_items.append({'text': 'hvplot', 'value': 'hvplot_single'})
        if _SEABORN_AVAILABLE:
            _backend_items.append({'text': 'seaborn', 'value': 'seaborn'})
        _backend_items.append({'text': 'matplotlib', 'value': 'matplotlib'})

        _default_backend = _backend_items[0]['value']

        self._reachable_backends = [i['value'] for i in _backend_items]

        self.select_backend = v.Select(
            v_model=_default_backend,
            items=_backend_items,
            label='Backend',
            outlined=True,
            hide_details=True,
            class_='mt-2 mb-2'
        )

        self.select_kind = v.Select(
            v_model=_KINDS_BY_BACKEND[_default_backend][0]['value'],
            items=_KINDS_BY_BACKEND[_default_backend],
            label='Plot Type',
            outlined=True,
            hide_details=True,
            class_='mt-2 mb-2'
        )

        def _on_backend_change(change):
            new_backend = change.get('new', _default_backend)
            new_items = _KINDS_BY_BACKEND.get(new_backend,
                                               _KINDS_BY_BACKEND['matplotlib'])
            self.select_kind.items = new_items
            current = self.select_kind.v_model
            if not any(i['value'] == current for i in new_items):
                self.select_kind.v_model = new_items[0]['value']

        self.select_backend.observe(_on_backend_change, names='v_model')

        self.switch_sharey = v.Switch(
            v_model=False,
            label='Shared Y Axis',
            dense=True,
            class_='mt-1 mb-1'
        )

        _tight = widgets.Layout(width='99%', height='32px', margin='4px 0')
        _tight_half = widgets.Layout(width='48%', height='32px', margin='4px 0')

        self.adv_title = widgets.Text(
            value='', placeholder='Plot title', layout=_tight,
        )
        self.adv_xlabel = widgets.Text(
            value='', placeholder='X axis label', layout=_tight,
        )
        self.adv_ylabel = widgets.Text(
            value='', placeholder='Y axis label', layout=_tight,
        )
        self.adv_linewidth = v.Slider(
            v_model=1.5, min=0.5, max=5.0, step=0.5,
            label='Line W.', dense=True, hide_details=True,
            thumb_label='always', thumb_size=18, class_='mt-7 mb-2',
        )
        self.adv_marker_size = v.Slider(
            v_model=8, min=2, max=20, step=1,
            label='Marker', dense=True, hide_details=True,
            thumb_label='always', thumb_size=18, class_='mt-7 mb-2',
        )
        self.adv_alpha = v.Slider(
            v_model=1.0, min=0.1, max=1.0, step=0.1,
            label='Alpha', dense=True, hide_details=True,
            thumb_label='always', thumb_size=18, class_='mt-7 mb-2',
        )
        self.adv_logx = v.Checkbox(
            v_model=False, label='Log X', dense=True, hide_details=True,
            class_='my-2 py-0 mr-4',
        )
        self.adv_logy = v.Checkbox(
            v_model=False, label='Log Y', dense=True, hide_details=True,
            class_='my-2 py-0 mr-4',
        )
        self.adv_grid = v.Checkbox(
            v_model=True, label='Grid', dense=True, hide_details=True,
            class_='my-2 py-0',
        )
        self.adv_xlim = v.RangeSlider(
            v_model=[0, 100], min=0, max=100, step=0.1,
            label='X', dense=True, hide_details=True,
            thumb_label='always', thumb_size=18, class_='mt-7 mb-2',
        )
        self.adv_ylim = v.RangeSlider(
            v_model=[0, 100], min=0, max=100, step=0.1,
            label='Y', dense=True, hide_details=True,
            thumb_label='always', thumb_size=18, class_='mt-7 mb-2',
        )
        self._xlim_set = False
        self._ylim_set = False

        def _on_xlim_change(change):
            self._xlim_set = True
            self._auto_replot()
        def _on_ylim_change(change):
            self._ylim_set = True
            self._auto_replot()
        self.adv_xlim.observe(_on_xlim_change, names='v_model')
        self.adv_ylim.observe(_on_ylim_change, names='v_model')

        _PALETTE_CHOICES = [
            {'text': 'Default', 'value': ''},
            {'text': 'tab10', 'value': 'tab10'},
            {'text': 'tab20', 'value': 'tab20'},
            {'text': 'Set1', 'value': 'Set1'},
            {'text': 'Set2', 'value': 'Set2'},
            {'text': 'Paired', 'value': 'Paired'},
            {'text': 'viridis', 'value': 'viridis'},
            {'text': 'plasma', 'value': 'plasma'},
            {'text': 'coolwarm', 'value': 'coolwarm'},
        ]
        self.adv_palette = v.Select(
            v_model='', items=_PALETTE_CHOICES,
            label='Palette', outlined=True, dense=True,
            hide_details=True, class_='my-2 py-0',
        )
        self.adv_aspect = v.Slider(
            v_model=0.6, min=0.3, max=1.5, step=0.1,
            label='Aspect', dense=True, hide_details=True,
            thumb_label='always', thumb_size=18, class_='mt-7 mb-2',
        )
        self.adv_ci = v.Select(
            v_model='95', items=[
                {'text': 'None', 'value': ''},
                {'text': '68%', 'value': '68'},
                {'text': '95%', 'value': '95'},
                {'text': '99%', 'value': '99'},
                {'text': 'sd', 'value': 'sd'},
            ],
            label='CI', outlined=True, dense=True,
            hide_details=True, class_='my-2 py-0',
        )

        def _adv_changed(*_):
            self._auto_replot()

        for _w in [self.adv_linewidth, self.adv_marker_size, self.adv_alpha,
                   self.adv_aspect]:
            _w.observe(_adv_changed, names='v_model')
        for _w in [self.adv_logx, self.adv_logy, self.adv_grid]:
            _w.observe(_adv_changed, names='v_model')
        for _w in [self.adv_palette, self.adv_ci]:
            _w.observe(_adv_changed, names='v_model')
        for _w in [self.adv_title, self.adv_xlabel, self.adv_ylabel]:
            _w.observe(_adv_changed, names='value')

        self._adv_panel = v.ExpansionPanels(
            v_model=None,
            children=[
                v.ExpansionPanel(children=[
                    v.ExpansionPanelHeader(
                        children=['Advanced'],
                        style_='font-size: 12px; min-height: 28px; padding: 0 8px;',
                    ),
                    v.ExpansionPanelContent(children=[
                        widgets.VBox(
                            [
                                self.adv_title,
                                self.adv_xlabel,
                                self.adv_ylabel,
                                self.adv_linewidth,
                                self.adv_marker_size,
                                self.adv_alpha,
                                widgets.HBox([self.adv_logx, self.adv_logy, self.adv_grid],
                                             layout=widgets.Layout(margin='4px 0')),
                                self.adv_xlim,
                                self.adv_ylim,
                                self.adv_palette,
                                self.adv_aspect,
                                self.adv_ci,
                            ],
                            layout=widgets.Layout(
                                width='100%',
                                min_height='700px',
                                overflow='hidden auto',
                                padding='4px 0',
                                margin='0',
                            ),
                        ),
                    ]),
                ]),
            ],
        )

        _valid_backends = {i['value'] for i in _backend_items}
        if self._default_backend and self._default_backend in _valid_backends:
            self.select_backend.v_model = self._default_backend
            _on_backend_change({'new': self._default_backend})

        _active_backend = self.select_backend.v_model
        _valid_kinds = {i['value'] for i in _KINDS_BY_BACKEND.get(_active_backend, [])}
        if self._default_kind and self._default_kind in _valid_kinds:
            self.select_kind.v_model = self._default_kind

        if self._default_x and self._default_x in self.numeric_columns:
            self.select_x.v_model = self._default_x
        if self._default_y and self._default_y in self.numeric_columns:
            self.select_y.v_model = self._default_y
        if self._default_hue and self._default_hue in self.all_columns:
            self.select_hue.v_model = self._default_hue
        if self._default_col and self._default_col in self.all_columns:
            self.select_col.v_model = self._default_col
        if self._default_row and self._default_row in self.all_columns:
            self.select_row.v_model = self._default_row
        if self._default_split and self._default_split in self.all_columns:
            self.select_split.v_model = self._default_split
        self.switch_sharey.v_model = self._default_sharey
        
        self.btn_load = v.Btn(
            children=['PLOT'],
            color='primary',
            small=True,
            block=True,
            class_='mb-1'
        )
        
        self.btn_reset = v.Btn(
            children=['Reset'],
            outlined=True,
            small=True,
            block=True
        )
        
        self.btn_load.on_event('click', self._on_load_plot)
        self.btn_reset.on_event('click', self._on_reset)

        self.btn_analyse = v.Btn(
            children=['Analyse'],
            color='secondary',
            small=True,
            block=True,
            class_='mb-1'
        )
        self.btn_analyse.on_event('click', self._on_analyse)

        from ipyfilechooser import FileChooser
        self.save_filechooser = FileChooser(
            path='.',
            title='',
            select_desc='Select',
            change_desc='Change',
            show_only_dirs=True,
            layout=widgets.Layout(width=f'{self.SIDEBAR_WIDTH - 16}px'),
        )
        self.save_format_select = v.Select(
            v_model='png',
            items=[
                {'text': 'PNG',  'value': 'png'},
                {'text': 'PDF',  'value': 'pdf'},
                {'text': 'SVG',  'value': 'svg'},
                {'text': 'JPEG', 'value': 'jpg'},
            ],
            label='Format',
            outlined=True,
            hide_details=True,
            dense=True,
            class_='mt-1 mb-1',
        )
        self.btn_save = v.Btn(
            children=[
                v.Icon(left=True, children=['mdi-content-save']),
                'Save Figure',
            ],
            outlined=True,
            small=True,
            block=True,
            color='secondary',
            class_='mt-1',
        )
        self.save_status_widget = v.Html(
            tag='span',
            children=[''],
            style_='font-size: 11px;',
        )
        self.btn_save.on_event('click', self._on_save_figure)

        self.save_section = widgets.VBox([
            v.Html(tag='div', children=['Save Figure'],
                   class_='caption grey--text text--darken-1 mt-1 mb-1'),
            self.save_filechooser,
            self.save_format_select,
            self.btn_save,
            self.save_status_widget,
        ], layout=widgets.Layout(width='100%'))

        def _toggle_save_visibility(change):
            is_hv = change.get('new', '') in ('hvplot', 'hvplot_single')
            self.save_section.layout.display = 'none' if is_hv else ''

        self.select_backend.observe(_toggle_save_visibility, names='v_model')
        _toggle_save_visibility({'new': self.select_backend.v_model})

        self.ai_request_input = widgets.Textarea(
            value='',
            placeholder=('describe a table view or a plot…\n'
                         'e.g. "rows since 2015 with emissions > 1, sorted", '
                         'or "plot co2 by country", '
                         'or "total co2 per country and plot a bar chart"'),
            rows=5,
            layout=widgets.Layout(
                width='99%',
                height='auto',
                min_height='100px',
                flex='0 0 auto',
            ),
        )

        self.btn_assist = v.Btn(
            children=[v.Icon(left=True, small=True, children=['mdi-auto-fix']),
                      'Assist'],
            small=True, block=True, outlined=True,
            color='primary', class_='mb-1',
        )
        self.btn_assist.on_event('click', self._on_assist)

        self.btn_ai_suggest = v.Btn(
            children=[v.Icon(left=True, small=True, children=['mdi-lightbulb-outline']),
                      'Suggest Improvement'],
            small=True, block=True, outlined=True,
            color='teal', class_='mb-1',
        )
        self.btn_ai_suggest.on_event('click', self._on_ai_suggest)

        self.btn_show_response = v.Btn(
            children=[v.Icon(left=True, small=True, children=['mdi-message-text-outline']),
                      'Show Response'],
            small=True, block=True, outlined=True,
            color='secondary', class_='mb-1',
        )
        self.btn_show_response.on_event('click', self._on_show_response)

        self.ai_status_widget = v.Html(
            tag='div',
            children=[''],
            style_='font-size: 11px; color: #757575; min-height: 16px;',
        )

        _accordion_children = []

        if self._ai_enabled:
            _accordion_children.append(v.ExpansionPanel(children=[
                v.ExpansionPanelHeader(children=['AI Assist']),
                v.ExpansionPanelContent(children=[
                    widgets.VBox(
                        [
                            self.ai_request_input,
                            self.btn_assist,
                            self.ai_status_widget,
                            v.Divider(class_='my-1'),
                            self.btn_ai_suggest,
                            self.btn_show_response,
                        ],
                        layout=widgets.Layout(
                            width='100%',
                            display='flex',
                            flex_flow='column',
                            align_items='stretch',
                        ),
                    ),
                ]),
            ]))

        _accordion_children += [
            v.ExpansionPanel(children=[
                v.ExpansionPanelHeader(children=['Plot Controls']),
                v.ExpansionPanelContent(children=[
                    self.select_x,
                    self.select_y,
                    self.select_hue,
                    self.select_col,
                    self.select_row,
                    self.select_split,
                    v.Divider(class_='my-1'),
                    self.select_backend,
                    self.select_kind,
                    self.switch_sharey,
                    self._adv_panel,
                    v.Divider(class_='my-1'),
                    self.btn_load,
                ]),
            ]),
        ]

        controls_accordion = v.ExpansionPanels(
            v_model=0,
            accordion=True,
            children=_accordion_children,
        )

        _sidebar_items = [
            controls_accordion,
            v.Divider(class_='my-1'),
            self.btn_reset,
        ]
        if self._ai_enabled:
            _sidebar_items += [v.Divider(class_='my-1'), self.btn_analyse]
        _sidebar_items += [v.Divider(class_='my-1'), self.save_section]
        controls = widgets.VBox(_sidebar_items)
        
        controls.layout = widgets.Layout(width='100%')
        sidebar_layout = widgets.Layout(
            width=f'{self.SIDEBAR_WIDTH}px',
            min_width=f'{self.SIDEBAR_WIDTH}px',
            height=f'{self.TOTAL_HEIGHT}px',
            flex='0 0 auto',
            border='1px solid #ddd',
            padding='6px',
            overflow='auto scroll',
        )
        return widgets.Box([controls], layout=sidebar_layout)
    
    def _build_right_panel(self):
        self.filter_rows = []
        self.filter_rows_box = widgets.VBox([])
        self.filter_summary_widget = v.Html(tag='div', children=[''])

        table_panel = widgets.VBox(
            [self._ft.widget],
            layout=widgets.Layout(
                width='100%',
                height=f'{self.TOTAL_HEIGHT}px',
                overflow='auto',
            ),
        )

        plot_area_height = self.TOTAL_HEIGHT
        plot_inner_height = plot_area_height - self.CARD_PADDING

        output_layout = widgets.Layout(width='100%', max_width='100%', overflow='auto visible')
        self.output_widget = widgets.Output(layout=output_layout)
        scroll_layout = widgets.Layout(width='100%', height=f'{plot_inner_height}px', overflow='auto')
        plot_scroll = widgets.Box([self.output_widget], layout=scroll_layout)

        plot_card = v.Card(
            children=[plot_scroll],
            class_='pa-2',
            style_=(
                f'height: {plot_area_height}px; '
                'width: 100%; '
                'display: flex; flex-direction: column; min-height: 0; overflow: auto;'
            )
        )

        self._pending_suggestion = None

        self.suggestion_text = v.Html(
            tag='span', children=[''],
            style_='font-size: 12px; color: #424242;',
        )
        self.btn_apply_suggestion = v.Btn(
            children=['Apply'],
            x_small=True, outlined=True, color='teal', class_='ml-2',
        )
        self.btn_apply_suggestion.on_event('click', self._on_apply_suggestion)

        self.btn_dismiss_suggestion = v.Btn(
            children=[v.Icon(x_small=True, children=['mdi-close'])],
            x_small=True, icon=True, class_='ml-1',
        )
        self.btn_dismiss_suggestion.on_event('click', self._on_dismiss_suggestion)

        self.suggestion_bar = v.Alert(
            children=[
                v.Html(tag='div',
                       children=[
                           self.suggestion_text,
                           self.btn_apply_suggestion,
                           self.btn_dismiss_suggestion,
                       ],
                       style_='display: flex; align-items: center; '
                              'justify-content: space-between; width: 100%;'),
            ],
            dense=True, text=True, type='info',
            class_='mb-1 py-1',
        )
        self.suggestion_bar.style_ = 'display: none;'

        plot_panel = widgets.VBox(
            [self.suggestion_bar, plot_card],
            layout=widgets.Layout(
                width='100%',
                height=f'{self.TOTAL_HEIGHT}px',
                min_width='0',
                overflow='hidden',
            ),
        )

        self.query_input = widgets.Text(
            value='',
            placeholder='Ask a question about the data…',
            continuous_update=False,
            layout=widgets.Layout(flex='1 1 auto'),
        )
        self.btn_ask = v.Btn(
            children=['Ask'],
            small=True,
            outlined=True,
            color='primary',
            class_='ml-2',
        )
        self.btn_ask.on_event('click', self._on_query)

        self.btn_direct_ask = self.btn_ask

        self.btn_clear_chat = v.Btn(
            children=[v.Icon(small=True, children=['mdi-delete-sweep'])],
            small=True,
            outlined=True,
            color='grey',
            class_='ml-1',
        )
        self.btn_clear_chat.on_event('click', self._on_clear_chat)

        self._chat_history = []

        query_row = widgets.HBox(
            [self.query_input, self.btn_ask, self.btn_clear_chat],
            layout=widgets.Layout(width='100%', align_items='center'),
        )

        self.thinking_output = widgets.Output(
            layout=widgets.Layout(
                width='100%',
                max_height='300px',
                overflow='auto',
                border='1px solid #e0e0e0',
                padding='8px',
            )
        )
        self._thinking_panel = v.ExpansionPanels(
            v_model=None,
            children=[
                v.ExpansionPanel(children=[
                    v.ExpansionPanelHeader(
                        children=['Thinking'],
                        style_='font-style: italic; color: #757575; font-size: 13px;',
                    ),
                    v.ExpansionPanelContent(children=[self.thinking_output]),
                ]),
            ],
            layout=widgets.Layout(width='100%'),
        )
        self._thinking_panel.layout = widgets.Layout(
            width='100%', display='none'
        )

        self.analysis_output = widgets.Output(
            layout=widgets.Layout(
                width='100%',
                overflow='auto',
            )
        )
        _answer_scroll = widgets.Box(
            [self.analysis_output],
            layout=widgets.Layout(
                width='100%',
                height=f'{self.TOTAL_HEIGHT - 120}px',
                overflow='auto',
            ),
        )

        analysis_panel = widgets.VBox(
            [
                query_row,
                v.Divider(class_='my-1'),
                self._thinking_panel,
                _answer_scroll,
            ],
            layout=widgets.Layout(
                width='100%',
                height=f'{self.TOTAL_HEIGHT}px',
                overflow='auto',
            ),
        )

        _tab_children = [table_panel, plot_panel]
        _tab_titles = ['Data Table', 'Plot']
        if self._ai_enabled:
            _tab_children.append(analysis_panel)
            _tab_titles.append('Analysis')
            self._analysis_tab_index = 2
        else:
            self._analysis_tab_index = None

        self.right_tabs = widgets.Tab(
            children=_tab_children,
            layout=widgets.Layout(flex='1 1 auto', min_width='0'),
        )
        for _i, _t in enumerate(_tab_titles):
            self.right_tabs.set_title(_i, _t)

        return self.right_tabs
    
    def _build_info_card(self):
        info_text = [
            v.ListItem(children=[
                v.ListItemContent(children=[
                    v.ListItemTitle(children=[f"📊 {self.df.shape[0]} rows × {self.df.shape[1]} columns"]),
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
            unique_vals = self.df[col].drop_nulls().unique().sort().to_list()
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
        preview_data = self.df.head(10).to_dicts()
        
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
        return widgets.VBox()
    
    def _validate_plot_params(self):
        valid_cols = set(getattr(self._ft, 'view_columns', []) or list(self.df.columns))
        if not self.select_x.v_model:
            return {'valid': False, 'error': 'X-axis column is required'}
        if not self.select_y.v_model:
            return {'valid': False, 'error': 'Y-axis column is required'}
        if self.select_x.v_model not in valid_cols:
            return {'valid': False, 'error': f'X column "{self.select_x.v_model}" not in the current table view'}
        if self.select_y.v_model not in valid_cols:
            return {'valid': False, 'error': f'Y column "{self.select_y.v_model}" not in the current table view'}

        return {'valid': True}
    
    def _get_plot_kwargs(self):

        def _scalar(v):
            if isinstance(v, list):
                return v[0] if v else None
            return v

        kwargs = {
            'x': _scalar(self.select_x.v_model),
            'y': _scalar(self.select_y.v_model),
            'kind': _scalar(self.select_kind.v_model),
            'sharey': self.switch_sharey.v_model,
        }

        if self.select_hue.v_model:
            kwargs['hue'] = _scalar(self.select_hue.v_model)
        if self.select_col.v_model:
            kwargs['col'] = _scalar(self.select_col.v_model)
        if self.select_row.v_model:
            kwargs['row'] = _scalar(self.select_row.v_model)
        if self.select_split.v_model:
            kwargs['split'] = _scalar(self.select_split.v_model)

        if self.adv_title.value:
            kwargs['suptitle'] = self.adv_title.value
        if self.adv_xlabel.value:
            kwargs['xlabel'] = self.adv_xlabel.value
        if self.adv_ylabel.value:
            kwargs['ylabel'] = self.adv_ylabel.value

        lw = self.adv_linewidth.v_model
        if lw != 1.5:
            kwargs['linewidth'] = lw
        ms = self.adv_marker_size.v_model
        if ms != 8:
            kwargs['marker_size'] = ms
        alpha = self.adv_alpha.v_model
        if alpha < 1.0:
            kwargs['alpha'] = alpha

        if self.adv_logx.v_model:
            kwargs['logx'] = True
        if self.adv_logy.v_model:
            kwargs['logy'] = True
        if not self.adv_grid.v_model:
            kwargs['grid'] = False

        if self._xlim_set:
            vals = self.adv_xlim.v_model
            if isinstance(vals, (list, tuple)) and len(vals) == 2:
                kwargs['xlim'] = (float(vals[0]), float(vals[1]))
        if self._ylim_set:
            vals = self.adv_ylim.v_model
            if isinstance(vals, (list, tuple)) and len(vals) == 2:
                kwargs['ylim'] = (float(vals[0]), float(vals[1]))

        palette = self.adv_palette.v_model
        if palette:
            kwargs['palette'] = palette

        aspect = self.adv_aspect.v_model
        if aspect != 0.6:
            kwargs['subplot_aspect'] = aspect

        ci = self.adv_ci.v_model
        if ci:
            kwargs['ci'] = int(ci) if ci.isdigit() else ci

        return kwargs

    def _auto_replot(self):
        if not self.select_x.v_model or not self.select_y.v_model:
            return
        if not self._last_figures and self.right_tabs.selected_index != 1:
            return
        if self._is_preview:
            return
        self._on_load_plot(None, None, None)

    def _on_load_plot(self, widget, event, data):
        validation = self._validate_plot_params()
        if not validation['valid']:
            self._show_error(validation['error'])
            return
        
        self.btn_load.disabled = True
        self.btn_reset.disabled = True
        self._last_figures.clear()
        self.right_tabs.selected_index = 1
        try:
            self.output_widget.clear_output(wait=True)
            
            with self.output_widget:
                import matplotlib.pyplot as plt
                kwargs = self._get_plot_kwargs()
                
                df_filtered = self._filtered_full_df()
                if df_filtered is None or len(df_filtered) == 0:
                    print("No rows match the current table filters.")
                    return
                if df_filtered.columns.duplicated().any():
                    df_filtered = df_filtered.loc[:, ~df_filtered.columns.duplicated()]
                df_filtered = df_filtered.reset_index(drop=True)

                def _hv_to_html(plot_obj):
                    import panel as _pn
                    import holoviews as _hv
                    from IPython.display import display as ipy_display

                    if not getattr(_pn.state, 'loaded', False):
                        _pn.extension()

                    if isinstance(plot_obj, _pn.viewable.Viewable):
                        pane = plot_obj
                    else:
                        pane = _pn.pane.HoloViews(plot_obj)

                    ipy_display(pane)
                    return None

                backend = self.select_backend.v_model
                split = kwargs.pop('split', None)
                plot_kwargs = kwargs

                panel_w = self._measure_panel_width()

                _mpl_dpi = 100
                _mpl_subplot_w_in = max(2.0, (panel_w - self.CARD_PADDING) * 0.9 / _mpl_dpi)
                _subplot_aspect = 0.6

                _plot_w_px = max(400, panel_w - self.CARD_PADDING)
                self.output_widget.layout.width     = f'{_plot_w_px}px'
                self.output_widget.layout.min_width = f'{_plot_w_px}px'

                _nrows = (len(df_filtered[plot_kwargs['row']].dropna().unique())
                          if plot_kwargs.get('row') and
                             plot_kwargs['row'] in df_filtered.columns
                          else 1)
                _ncols = (len(df_filtered[plot_kwargs['col']].dropna().unique())
                          if plot_kwargs.get('col') and
                             plot_kwargs['col'] in df_filtered.columns
                          else 1)
                _subplot_h_px = _mpl_subplot_w_in * _subplot_aspect * _mpl_dpi
                _fig_h_px     = int(_nrows * _subplot_h_px * 1.15 + 60)
                _panel_min_px = self.TOTAL_HEIGHT - self.FILTER_CARD_H - self.CARD_PADDING
                _output_h_px  = max(_panel_min_px, _fig_h_px)

                self.output_widget.layout.height    = f'{_output_h_px}px'
                self.output_widget.layout.min_height = f'{_output_h_px}px'

                _mpl_figsize = (_mpl_subplot_w_in, _mpl_subplot_w_in * _subplot_aspect)

                def _post_render(fig, xlabel, ylabel, logx, logy, grid, xlim, ylim):
                    for ax in fig.get_axes():
                        if xlabel:
                            ax.set_xlabel(xlabel)
                        if ylabel:
                            ax.set_ylabel(ylabel)
                        if logx:
                            ax.set_xscale('log')
                        if logy:
                            ax.set_yscale('log')
                        if grid is not None:
                            ax.grid(grid)
                        if xlim:
                            ax.set_xlim(xlim)
                        if ylim:
                            ax.set_ylim(ylim)
                    fig.tight_layout()

                def _do_plot(data, **kw):
                    _xlabel = kw.pop('xlabel', None)
                    _ylabel = kw.pop('ylabel', None)
                    _logx = kw.pop('logx', False)
                    _logy = kw.pop('logy', False)
                    _grid = kw.pop('grid', None)
                    _xlim = kw.pop('xlim', None)
                    _ylim = kw.pop('ylim', None)
                    _palette_kw = kw.pop('palette', None)
                    _ci_kw = kw.pop('ci', None)
                    _marker_size = kw.pop('marker_size', None)
                    _linewidth = kw.pop('linewidth', None)
                    _adv_aspect = kw.pop('subplot_aspect', None)
                    _effective_aspect = _adv_aspect if _adv_aspect is not None else _subplot_aspect

                    if backend == 'seaborn':
                        if _palette_kw:
                            kw.setdefault('palette', _palette_kw)
                        _kw_kind = kw.get('kind', '')
                        if _ci_kw is not None and _kw_kind in ('line', 'line_marker'):
                            if isinstance(_ci_kw, int):
                                kw.setdefault('errorbar', ('ci', _ci_kw))
                            elif _ci_kw == 'sd':
                                kw.setdefault('errorbar', 'sd')
                        if _linewidth:
                            kw.setdefault('linewidth', _linewidth)
                        if _marker_size:
                            kw.setdefault('markersize', _marker_size)
                    elif backend == 'matplotlib':
                        if _linewidth:
                            kw.setdefault('linewidth', _linewidth)
                        if _marker_size:
                            kw.setdefault('markersize', _marker_size)
                    elif backend in ('hvplot', 'hvplot_single'):
                        if _linewidth:
                            kw.setdefault('line_width', _linewidth)
                        if _marker_size:
                            kw.setdefault('size', _marker_size)
                        if _palette_kw and 'hue' not in kw:
                            kw.setdefault('cmap', _palette_kw)

                    if backend in ('hvplot', 'hvplot_single'):
                        kw.pop('suptitle', None)
                        if _logx:
                            kw.setdefault('logx', True)
                        if _logy:
                            kw.setdefault('logy', True)
                        if _grid is not None:
                            kw['grid'] = _grid
                        if _xlim:
                            kw.setdefault('xlim', _xlim)
                        if _ylim:
                            kw.setdefault('ylim', _ylim)
                        if _xlabel:
                            kw.setdefault('xlabel', _xlabel)
                        if _ylabel:
                            kw.setdefault('ylabel', _ylabel)
                        if _adv_aspect is not None:
                            kw['height'] = max(200, int(panel_w * 0.9 * _adv_aspect))
                        if backend == 'hvplot':
                            p = plot_hvplot(data, panel_width=panel_w, **kw)
                        else:
                            p = plot_hvplot_single(data, panel_width=panel_w, **kw)
                        _hv_to_html(p)
                    elif backend == 'seaborn':
                        try:
                            plot_seaborn(data, subplot_w_in=_mpl_subplot_w_in,
                                         subplot_aspect=_effective_aspect, **kw)
                        except Exception as _sns_err:
                            import logging as _logging
                            _logging.getLogger(__name__).debug(
                                "Seaborn failed (%s); falling back to matplotlib.", _sns_err
                            )
                            plt.close('all')
                            _mpl_kw = {k: v for k, v in kw.items()
                                       if k not in ('errorbar', 'palette')}
                            plot_matplotlib(data, figsize=_mpl_figsize,
                                            subplot_aspect=_effective_aspect, **_mpl_kw)
                        _label = kw.get('suptitle') or ''
                        for fig_num in plt.get_fignums():
                            fig = plt.figure(fig_num)
                            _post_render(fig, _xlabel, _ylabel, _logx, _logy,
                                         _grid, _xlim, _ylim)
                            self._last_figures.append((fig, _label))
                            _display_mpl_figure(fig)
                        plt.close('all')
                    else:
                        plot_matplotlib(data, figsize=_mpl_figsize,
                                        subplot_aspect=_effective_aspect, **kw)
                        _label = kw.get('suptitle') or ''
                        for fig_num in plt.get_fignums():
                            fig = plt.figure(fig_num)
                            _post_render(fig, _xlabel, _ylabel, _logx, _logy,
                                         _grid, _xlim, _ylim)
                            self._last_figures.append((fig, _label))
                            _display_mpl_figure(fig)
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
        finally:
            self.btn_load.disabled = False
            self.btn_reset.disabled = False

    def _set_ai_status(self, message: str, color: str = '#757575') -> None:
        self.ai_status_widget.style_ = (
            f'font-size: 11px; color: {color}; min-height: 16px;'
        )
        self.ai_status_widget.children = [message]

    def _set_table_status(self, message: str, color: str = '#757575') -> None:
        self.ai_status_widget.style_ = (
            f'font-size: 11px; color: {color}; min-height: 16px;'
        )
        self.ai_status_widget.children = [message]

    def _view_summary(self, view, ops) -> str:
        n = len(view)
        m = view.shape[1]

        def fmt(o):
            t = o.get("op")
            if t == "filter":
                return f"filter {o['column']} {o['operator']} {o.get('value')}"
            if t == "group":
                agg = ", ".join(f"{c}={f}" for c, f in (o.get('agg') or {}).items()) or "count"
                return f"group by {o['column']} ({agg})"
            if t == "sort":
                return f"sort by {o['column']} {'descending' if o.get('desc') else 'ascending'}"
            if t == "topk":
                return f"top {o.get('k')} by {o['column']}"
            if t == "select":
                return f"keep columns {', '.join(o['columns'])}"
            if t == "rename":
                return f"rename {o['column']} to {o['to']}"
            if t == "derive":
                return f"derive {o['column']} = {o['expression']}"
            return str(o)

        if not ops:
            return f"{n:,} rows x {m} cols — the full dataset"
        ops_desc = " \u2192 ".join(fmt(o) for o in ops)
        return f"{n:,} rows x {m} cols; already applied: {ops_desc}"

    def _refresh_plot_columns(self) -> None:
        if getattr(self._ft, '_view_ops', None):
            view = self._ft.filtered_df
            cols = list(view.columns)
            num = [c for c in cols if pd.api.types.is_numeric_dtype(view[c])]
        else:
            cols = list(self.all_columns)
            num = list(self.numeric_columns)

        num_items = [{'text': c, 'value': c} for c in num]
        all_items = [{'text': c, 'value': c} for c in cols]
        self.select_x.items = num_items
        self.select_y.items = num_items
        for w in (self.select_hue, self.select_col, self.select_row,
                  self.select_split):
            w.items = all_items

        colset = set(cols)
        for w in (self.select_x, self.select_y, self.select_hue, self.select_col,
                  self.select_row, self.select_split):
            if w.v_model not in colset:
                w.v_model = None

    def _table_pandas(self):
        if self.df is None:
            return pd.DataFrame()
        return self.df if isinstance(self.df, pd.DataFrame) else _polars_to_pandas(self.df)

    def _on_assist(self, widget, event, data):
        request = self.ai_request_input.value.strip()
        if not request:
            self._set_table_status('Enter a request first.', '#e65100')
            return
        if self.df is None:
            self._set_table_status('Load data first.', '#e65100')
            return
        if self._llm is None:
            self._set_table_status('No LLM configured.', '#e65100')
            return

        self.btn_assist.disabled = True
        self.btn_assist.loading = True
        try:
            from viztable.llm.routing import route_request
            route = route_request(self._llm, request)

            detail = {
                "request": request,
                "route": route.purpose,
                "route_reason": route.reason or None,
            }

            if route.purpose == "none":
                self._last_llm_response = json.dumps(detail, indent=2, default=str)
                self._set_table_status(
                    f'Assist: no matching action. {route.reason or ""}'.strip(),
                    '#e65100')
                return

            targets = []
            if route.table:
                targets.append("table")
            if route.plot:
                targets.append("plot")
            self._set_table_status(
                f'Assist: routing to {", ".join(targets)}…', '#2e7d32')

            if route.table:
                self._on_ai_table_ops(widget, event, data)
            if route.plot:
                self._on_ai_build_plot(widget, event, data)

            detail["table_ops"] = list(getattr(self._ft, '_view_ops', []))
            if route.plot:
                detail["plot"] = {
                    "x": self.select_x.v_model, "y": self.select_y.v_model,
                    "kind": getattr(self.select_kind, 'v_model', None),
                    "backend": self.select_backend.v_model,
                }
            self._last_llm_response = json.dumps(detail, indent=2, default=str)

            result = "".join(str(x) for x in self.ai_status_widget.children if x)
            self._set_table_status(
                f'Assist \u2192 {", ".join(targets)}: {result}', '#2e7d32')
        except Exception as e:
            self._set_table_status(f'Assist failed: {e}', '#c62828')
        finally:
            self.btn_assist.disabled = False
            self.btn_assist.loading = False

    def _on_ai_table_ops(self, widget, event, data):
        request = self.ai_request_input.value.strip()
        if not request:
            self._set_table_status('Describe the table view you want first.', '#e65100')
            return
        if self.df is None:
            self._set_table_status('Load data first.', '#e65100')
            return
        if self._llm is None:
            self._set_table_status('No LLM configured.', '#e65100')
            return

        view = self._ft.filtered_df
        if view is None or len(view) == 0:
            self._set_table_status('No rows in the current view.', '#e65100')
            return
        view_cols = list(view.columns)
        num_cols = [c for c in view_cols
                    if pd.api.types.is_numeric_dtype(view[c])]
        cat_cols = [c for c in view_cols if c not in num_cols]
        summary = self._view_summary(view, self._ft._view_ops)

        self._set_table_status('Asking the LLM…')
        try:
            from viztable.llm.tableops import suggest_table_ops
            spec = suggest_table_ops(self._llm, view, request, view_cols,
                                     num_cols, cat_cols, view_summary=summary)
            if not spec.ok:
                self._set_table_status(spec.error, '#c62828')
                return
            if not spec.ops:
                self._set_table_status('No expressible operations '
                                       f'{(spec.reason or "").strip() or "— try rewording"}.',
                                       '#e65100')
                return
            self._ft.apply_ops(spec.ops)
            summary = ', '.join(str(o.get('op')) for o in spec.ops)
            self._set_table_status(f"Applied {len(spec.ops)} op(s): {summary}", '#2e7d32')
            self._refresh_plot_columns()
            self.right_tabs.selected_index = 0
        except Exception as e:
            self._set_table_status(f'Failed: {e}', '#c62828')

    def _on_table_reset(self, widget, event, data):
        self._ft.clear_ops()
        self._refresh_plot_columns()
        self._set_table_status('Table view reset to the full data.', '#2e7d32')

    def _ai_context(self):
        if self.df is None:
            self._set_ai_status('Load data first.', '#e65100')
            return None
        if self._llm is None:
            self._set_ai_status('No LLM configured.', '#e65100')
            return None

        filtered = self._filtered_full_df()
        if filtered is None or len(filtered) == 0:
            self._set_ai_status('No rows match the current filters.', '#e65100')
            return None
        if isinstance(filtered, pl.DataFrame):
            filtered = _polars_to_pandas(filtered)

        if getattr(self._ft, '_view_ops', None):
            from pandas.api.types import is_numeric_dtype
            numeric_cols = [c for c in filtered.columns
                            if is_numeric_dtype(filtered[c])]
            all_cols = list(filtered.columns)
        else:
            numeric_cols = list(self.numeric_columns)
            all_cols = list(self.all_columns)

        return (
            filtered,
            numeric_cols,
            all_cols,
            list(getattr(self, '_reachable_backends',
                         [i['value'] for i in self.select_backend.items])),
        )

    def _apply_plot_params(self, params: dict) -> None:
        if 'backend' in params:
            self.select_backend.v_model = params['backend']

        widget_for = {
            'x': self.select_x,
            'y': self.select_y,
            'hue': self.select_hue,
            'col': self.select_col,
            'row': self.select_row,
            'split': self.select_split,
        }
        for key, widget in widget_for.items():
            if key in params:
                widget.v_model = params[key]

        if 'kind' in params:
            self.select_kind.v_model = params['kind']
        if 'sharey' in params:
            self.switch_sharey.v_model = bool(params['sharey'])

        _adv_map = {
            'suptitle': ('adv_title', 'value'),
            'xlabel': ('adv_xlabel', 'value'),
            'ylabel': ('adv_ylabel', 'value'),
            'linewidth': ('adv_linewidth', 'v_model'),
            'marker_size': ('adv_marker_size', 'v_model'),
            'alpha': ('adv_alpha', 'v_model'),
            'logx': ('adv_logx', 'v_model'),
            'logy': ('adv_logy', 'v_model'),
            'grid': ('adv_grid', 'v_model'),
            'palette': ('adv_palette', 'v_model'),
            'subplot_aspect': ('adv_aspect', 'v_model'),
            'ci': ('adv_ci', 'v_model'),
        }
        for key, (attr, prop) in _adv_map.items():
            if key in params:
                widget = getattr(self, attr, None)
                if widget is not None:
                    val = params[key]
                    if key == 'ci' and val is not None:
                        val = str(val)
                    setattr(widget, prop, val)

        if 'xlim' in params and params['xlim']:
            self.adv_xlim.v_model = list(params['xlim'])
            self._xlim_set = True
        if 'ylim' in params and params['ylim']:
            self.adv_ylim.v_model = list(params['ylim'])
            self._ylim_set = True

    def _on_ai_build_plot(self, widget, event, data):
        request = self.ai_request_input.value.strip()
        if not request:
            self._set_ai_status('Describe the plot you want first.', '#e65100')
            return

        ctx = self._ai_context()
        if ctx is None:
            return
        df_pd, numeric_cols, all_cols, backends = ctx

        self._set_ai_status('Asking the LLM…')
        try:
            from viztable.llm.plotting import suggest_plot
            spec = suggest_plot(
                self._llm, df_pd, request, numeric_cols, all_cols, backends,
            )
            if not spec.ok:
                self._set_ai_status(spec.error, '#c62828')
                return

            self._apply_plot_params(spec.params)
            summary = ', '.join(f'{k}={v}' for k, v in spec.params.items())
            self._set_ai_status(summary, '#2e7d32')
            self._on_load_plot(None, None, None)
        except Exception as e:
            self._set_ai_status(f'Failed: {e}', '#c62828')

    def _on_ai_suggest(self, widget, event, data):
        ctx = self._ai_context()
        if ctx is None:
            return
        df_pd, numeric_cols, all_cols, backends = ctx

        current = self._get_plot_kwargs()
        self.btn_ai_suggest.disabled = True
        self.btn_ai_suggest.loading = True
        self._set_ai_status('Reviewing the current plot…')
        try:
            from viztable.llm.plotting import critique_plot
            spec = critique_plot(
                self._llm, df_pd, current, self.select_backend.v_model,
                numeric_cols, all_cols, backends,
            )
            if not spec.ok:
                self._set_ai_status(spec.error, '#e65100')
                self._hide_suggestion()
                return

            self._show_suggestion(spec)
            self._set_ai_status('Suggestion shown on the Plot tab.', '#2e7d32')
            self.right_tabs.selected_index = 1
        except Exception as e:
            self._set_ai_status(f'Failed: {e}', '#c62828')
        finally:
            self.btn_ai_suggest.disabled = False
            self.btn_ai_suggest.loading = False

    def _show_suggestion(self, spec) -> None:
        self._pending_suggestion = spec.params
        changes = ', '.join(
            f'{k}={"(clear)" if v is None else v}' for k, v in spec.params.items()
        )
        reason = spec.reason or 'Suggested change'
        self.suggestion_text.children = [f'{reason}  —  {changes}']
        self.suggestion_bar.style_ = ''

    def _hide_suggestion(self, *_args) -> None:
        self._pending_suggestion = None
        self.suggestion_bar.style_ = 'display: none;'
        self.suggestion_text.children = ['']

    def _on_apply_suggestion(self, widget, event, data):
        params = self._pending_suggestion
        if not params:
            self._hide_suggestion()
            return
        self._apply_plot_params(params)
        self._hide_suggestion()
        self._set_ai_status('Suggestion applied.', '#2e7d32')
        self._on_load_plot(None, None, None)

    def _on_dismiss_suggestion(self, widget, event, data):
        self._hide_suggestion()

    def _on_show_response(self, widget, event, data):
        from IPython.display import display as ipy_display, Markdown

        text = getattr(self, '_last_llm_response', None)
        if not text or not str(text).strip():
            self._set_ai_status('No Assist details yet — run Assist first.',
                                '#e65100')
            return

        self._focus_analysis_tab()
        self.analysis_output.clear_output()
        with self.analysis_output:
            ipy_display(Markdown(
                f'**Last Assist routing / spec**\n\n```json\n{str(text)}\n```'
            ))
        self._set_ai_status('Last Assist routing / spec shown on the Analysis tab.',
                            '#2e7d32')

    def _on_reset(self, widget, event, data):
        self.select_x.v_model = None
        self.select_y.v_model = None
        self.select_split.v_model = None
        self.select_hue.v_model = None
        self.select_col.v_model = None
        self.select_row.v_model = None
        self.select_kind.v_model = 'line'
        self.select_backend.v_model = self.select_backend.items[0]['value']
        self.switch_sharey.v_model = False
        self.filter_rows.clear()
        self.filter_rows_box.children = []
        self._update_filter_summary()
        self._ft.clear_ops()
        self._refresh_plot_columns()
        self.ai_request_input.value = ''
        self._set_table_status('')
        self.output_widget.clear_output()
        self._hide_suggestion()
        self._set_ai_status('')

    def _focus_analysis_tab(self) -> None:
        if getattr(self, '_analysis_tab_index', None) is not None:
            self.right_tabs.selected_index = self._analysis_tab_index

    def _resolve_analysis_engine(self):
        return 'dfagent' if self._dfagent is not None else 'direct'

    def _prepare_analysis(self):
        import ipyvuetify as _v

        if self.df is None:
            self.analysis_output.append_display_data(
                _v.Alert(children=['Load data first.'], type='warning')
            )
            return None

        if self._dfagent is None and self._llm is None:
            self.analysis_output.append_display_data(
                _v.Alert(
                    children=['No analysis engine. Pass llm= (or dfagent=) '
                              'when creating the dashboard.'],
                    type='warning',
                )
            )
            return None

        filtered = self._filtered_full_df()
        if filtered is None or len(filtered) == 0:
            self.analysis_output.append_display_data(
                _v.Alert(
                    children=['No rows match the current filters.'],
                    type='warning',
                )
            )
            return None

        if isinstance(filtered, pl.DataFrame):
            filtered = _polars_to_pandas(filtered)

        return filtered

    def _filtered_polars_df(self):
        if self.df is None:
            return self.df
        filtered = self._ft.filtered_df
        if filtered is None or filtered.shape[0] == 0:
            return None
        return pl.from_pandas(filtered)

    def _show_thinking(self, thinking: str) -> None:
        if thinking:
            self._thinking_panel.layout.display = ''
            self.thinking_output.clear_output(wait=True)
            with self.thinking_output:
                from IPython.display import display as ipy_display, Markdown
                ipy_display(Markdown(f"```\n{thinking}\n```"))
        else:
            self._thinking_panel.layout.display = 'none'
            self.thinking_output.clear_output(wait=True)

    def _on_analyse(self, widget, event, data):
        import ipyvuetify as _v
        from IPython.display import Markdown

        self._focus_analysis_tab()
        self._chat_history = []
        self.analysis_output.clear_output()
        self._show_thinking('')

        filtered = self._prepare_analysis()
        if filtered is None:
            return

        engine = self._resolve_analysis_engine()

        self.btn_analyse.disabled = True
        self.btn_ask.disabled = True
        self.btn_analyse.loading = True
        self.btn_ask.loading = True
        self.analysis_output.append_display_data(
            _v.Alert(
                children=[f'Running analysis ({engine})…'],
                type='info',
            )
        )

        try:
            if engine == 'dfagent':
                report, thinking = self._dfagent.analyze_with_thinking(filtered)
            else:
                from viztable.llm.analysis import direct_analyze
                aggregates = ''
                if self._is_preview:
                    from viztable.llm.compute import compute_aggregates
                    try:
                        aggregates = compute_aggregates(self._filtered_polars_df())
                    except Exception as _agg_err:
                        import logging as _logging
                        _logging.getLogger(__name__).debug(
                            "Aggregate computation failed (%s); report will rely "
                            "on the sampled context alone.", _agg_err
                        )
                report, thinking = direct_analyze(
                    self._llm, filtered,
                    metadata_context=self._metadata_context(),
                    aggregates_context=aggregates,
                ), ''

            self._show_thinking(thinking)
            self.analysis_output.clear_output()
            with self.analysis_output:
                from IPython.display import display as ipy_display
                ipy_display(Markdown(report))
        except Exception as e:
            self.analysis_output.clear_output()
            self.analysis_output.append_display_data(
                _v.Alert(
                    children=[f'Analysis failed: {e}\n{traceback.format_exc()}'],
                    type='error',
                )
            )
        finally:
            self.btn_analyse.disabled = False
            self.btn_ask.disabled = False
            self.btn_analyse.loading = False
            self.btn_ask.loading = False

    def _on_query(self, widget, event, data):
        from viztable.llm.compute import QueryBudgetExceededError
        """Answer a question about the filtered data.

        Routes through the supplied ``dfagent`` when one was given to the
        constructor, otherwise queries ``llm`` directly. Either way the
        exchange is appended to the conversation, and for the direct route the
        prior turns are sent along so follow-up questions have context.
        """
        self._focus_analysis_tab()

        question = self.query_input.value.strip()
        if not question:
            return

        self.query_input.value = ''

        filtered = self._prepare_analysis()
        if filtered is None:
            return

        engine = self._resolve_analysis_engine()

        prior = list(self._chat_history)
        self._chat_history.append({"role": "user", "content": question})

        self._show_thinking('')
        self.btn_analyse.disabled = True
        self.btn_ask.disabled = True
        self.btn_analyse.loading = True
        self.btn_ask.loading = True
        self._render_chat_history(loading=True)

        try:
            if engine == 'dfagent':
                meta = self._metadata_context()
                q_with_meta = (
                    f"{meta}\n\n{question}" if meta else question
                )
                answer, thinking = self._dfagent.query_with_thinking(
                    filtered, q_with_meta
                )
            else:
                if self._is_preview and self._query_mode != 'direct':
                    if self._query_mode == 'auto':
                        from viztable.llm.compute import auto_query
                        answer = auto_query(
                            self._llm, self._filtered_polars_df(), question,
                            metadata_context=self._metadata_context(),
                            context_rows=self._context_rows,
                            context_budget=self._context_budget,
                        )
                    else:
                        from viztable.llm.compute import compute_query
                        answer = compute_query(
                            self._llm, self._filtered_polars_df(), question,
                            metadata_context=self._metadata_context(),
                        )
                else:
                    from viztable.llm.analysis import direct_query
                    answer = direct_query(
                        self._llm, filtered, question,
                        history=prior,
                        metadata_context=self._metadata_context(),
                        max_rows=self._context_rows,
                    )
                thinking = ''

            self._chat_history.append({"role": "assistant", "content": answer})
            self._show_thinking(thinking)
            self._render_chat_history()
        except QueryBudgetExceededError as e:
            agent = getattr(self, '_dfagent', None)
            if agent is not None:
                try:
                    filtered = self._filtered_polars_df()
                    meta = self._metadata_context()
                    q = f"{meta}\n\n{question}" if meta else question
                    answer, thinking = agent.query_with_thinking(filtered, q)
                except Exception as esc:
                    self._chat_history.append({
                        "role": "assistant",
                        "content": ("Query exceeds the model context budget and the "
                                    f"external agent also failed: {esc}"),
                    })
                else:
                    self._chat_history.append({"role": "assistant",
                                               "content": answer})
                    self._show_thinking(thinking)
                self._render_chat_history()
            else:
                self._chat_history.append({
                    "role": "assistant",
                    "content": ("Query cannot be processed: the result exceeds the "
                                "model context budget and no external agent is "
                                f"configured to handle it. ({e})"),
                })
                self._render_chat_history()
        except Exception as e:
            self._chat_history.append({
                "role": "assistant",
                "content": f'Query failed ({engine}): {e}',
            })
            self._render_chat_history()
        finally:
            self.btn_analyse.disabled = False
            self.btn_ask.disabled = False
            self.btn_analyse.loading = False
            self.btn_ask.loading = False

    def _on_direct_query(self, widget, event, data):
        return self._on_query(widget, event, data)

    def _on_clear_chat(self, widget, event, data):
        self._chat_history = []
        self.analysis_output.clear_output()
        self._show_thinking('')

    def _render_chat_history(self, loading: bool = False):
        from IPython.display import display as ipy_display, HTML

        self.analysis_output.clear_output()
        with self.analysis_output:
            for msg in self._chat_history:
                if msg["role"] == "user":
                    ipy_display(HTML(
                        f'<div style="background:#e3f2fd; padding:8px 12px; '
                        f'margin:6px 0 6px 20%; border-radius:12px; '
                        f'text-align:right; font-size:14px;">'
                        f'<b>You:</b> {self._escape_html(msg["content"])}</div>'
                    ))
                else:
                    from IPython.display import Markdown
                    ipy_display(HTML(
                        '<div style="background:#f5f5f5; padding:8px 12px; '
                        'margin:6px 20% 6px 0; border-radius:12px; '
                        'font-size:14px;">'
                        '<b>LLM:</b></div>'
                    ))
                    ipy_display(Markdown(msg["content"]))

            if loading:
                ipy_display(HTML(
                    '<div style="background:#f5f5f5; padding:8px 12px; '
                    'margin:6px 20% 6px 0; border-radius:12px; '
                    'font-size:14px; color:#888; font-style:italic;">'
                    '⏳ Thinking…</div>'
                ))

    @staticmethod
    def _escape_html(text: str) -> str:
        return (text
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace("\n", "<br>"))

    def _on_save_figure(self, widget, event, data):
        import os
        import re

        self.save_status_widget.children = ['']

        if not self._last_figures:
            self.save_status_widget.children = ['⚠ No figure to save. Load a plot first.']
            return

        directory = (self.save_filechooser.selected or
                     self.save_filechooser.selected_path or '.')
        if not os.path.isdir(directory):
            directory = os.path.dirname(directory) or '.'

        try:
            os.makedirs(directory, exist_ok=True)
        except Exception as e:
            self.save_status_widget.children = [f'⚠ Cannot create directory: {e}']
            return

        ext = self.save_format_select.v_model or 'png'

        def _safe_name(label):
            if not label:
                x = self.select_x.v_model or 'x'
                y = self.select_y.v_model or 'y'
                return f'{y}_vs_{x}'
            return re.sub(r'[^\w\-]', '_', label).strip('_')

        self.btn_save.disabled = True
        try:
            for entry in self._last_figures:
                if isinstance(entry, tuple):
                    fig, label = entry
                else:
                    fig, label = entry, ''
                stem = _safe_name(label)
                path = os.path.join(directory, f'{stem}.{ext}')
                fig.savefig(path, bbox_inches='tight', dpi=150)
            self.save_status_widget.children = ['✓ Saved']
        except Exception as e:
            self.save_status_widget.children = [f'✗ Error: {e}']
        finally:
            self.btn_save.disabled = False
    
    def _show_error(self, message: str):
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
        if isinstance(df_filtered, pl.DataFrame):
            df_filtered = _polars_to_pandas(df_filtered)
        if df_filtered.columns.duplicated().any():
            df_filtered = df_filtered.loc[:, ~df_filtered.columns.duplicated()]
        df_filtered = df_filtered.reset_index(drop=True)

        unique_values = list(df_filtered[split].unique())

        if len(unique_values) == 0:
            out = widgets.Output()
            with out:
                print(f"No data: split column '{split}' has no unique values after filtering.")
            return out

        outputs = []
        for value in unique_values:
            label = f"{split}: {value}"
            subset = df_filtered[df_filtered[split] == value].copy()
            if subset.columns.duplicated().any():
                subset = subset.loc[:, ~subset.columns.duplicated()]
            subset = subset.reset_index(drop=True)
            out = widgets.Output()
            with out:
                try:
                    _do_plot(subset, **{**plot_kwargs, 'suptitle': label})
                except Exception:
                    print(f"Error plotting {label}:\n{traceback.format_exc()}")
            outputs.append(out)

        btn_items = [
            v.Btn(
                children=[f"{split}: {val}"],
                value=i,
                small=True,
                outlined=True,
                class_='ma-1',
            )
            for i, val in enumerate(unique_values)
        ]
        toggle = v.BtnToggle(
            v_model=0,
            children=btn_items,
            mandatory=True,
            color='primary',
            style_='flex-wrap: wrap; row-gap: 4px;',
            class_='pa-1',
        )

        content_box = widgets.Box(
            [outputs[0]],
            layout=widgets.Layout(width='100%'),
        )

        def on_tab_change(change):
            idx = change.get('new')
            if idx is not None and 0 <= idx < len(outputs):
                content_box.children = [outputs[idx]]

        toggle.observe(on_tab_change, names='v_model')

        return widgets.VBox(
            [toggle, content_box],
            layout=widgets.Layout(width='100%'),
        )

    def display(self):
        ui = self.build_ui()
        display(ui)
