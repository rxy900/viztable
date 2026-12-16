import pandas as pd
import ipyvuetify as v
import ipywidgets as widgets
from typing import Callable, Optional

try:
    import polars as pl
    _POLARS_AVAILABLE = True
except ImportError:
    _POLARS_AVAILABLE = False

try:
    from ipydatagrid import DataGrid
    _IPYDATAGRID_AVAILABLE = True
except ImportError:
    _IPYDATAGRID_AVAILABLE = False

def _polars_to_pandas(df) -> "pd.DataFrame":
    try:
        return df.to_pandas()
    except Exception:
        import io
        buf = io.StringIO()
        df.write_csv(buf)
        buf.seek(0)
        return pd.read_csv(buf)

class FilterableTable:

    def __init__(self,
                 df,
                 on_filter_change: Optional[Callable] = None,
                 table_height: str = "500px"):
        if _POLARS_AVAILABLE and isinstance(df, pl.DataFrame):
            df = _polars_to_pandas(df)
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"df must be a pandas or polars DataFrame, got {type(df)}")

        self._df = df.copy()
        self._on_filter_change = on_filter_change
        self._table_height = table_height
        self._active_filters: dict = {col: set() for col in df.columns}
        self._checkbox_map: dict = {}
        self._menu_map: dict = {}
        self._select_all_map: dict = {}

        self._table = self._build_table()
        filter_bar_children = self._build_filter_controls()
        reset_btn = v.Btn(
            text=True,
            small=True,
            class_="ml-2",
            children=["Reset", v.Icon(right=True, children=["mdi-filter-off"])],
        )
        reset_btn.on_event("click", lambda *_: self.reset_filters())
        self._filter_bar = widgets.HBox(
            filter_bar_children + [reset_btn],
            layout=widgets.Layout(flex_flow="row wrap", align_items="center", margin="4px 0"),
        )
        self._chip_row = widgets.HBox(
            [],
            layout=widgets.Layout(flex_flow="row wrap", margin="2px 0"),
        )

        self.widget = widgets.VBox(
            [self._filter_bar, self._chip_row, self._table],
            layout=widgets.Layout(width="100%"),
        )

        self.tab = widgets.Tab(
            children=[self.widget],
            layout=widgets.Layout(width="100%"),
        )
        self.tab.set_title(0, "Data Table")

    def reset_filters(self):
        for col in list(self._active_filters):
            for val in list(self._active_filters[col]):
                self._sync_checkbox(col, val, False)
            self._active_filters[col] = set()
            self._sync_select_all(col, False, False)
        self._refresh()

    def reload_df(self, df) -> None:
        if _POLARS_AVAILABLE and isinstance(df, pl.DataFrame):
            df = _polars_to_pandas(df)
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"df must be a pandas or polars DataFrame, got {type(df)}")
        self._df = df.copy()
        self._active_filters = {col: set() for col in df.columns}
        self._checkbox_map = {}
        self._menu_map = {}
        self._select_all_map = {}

        headers = [{"text": col, "value": col, "sortable": True} for col in df.columns]
        items = [{k: self._fmt(val) for k, val in row.items()}
                 for row in df.to_dict(orient="records")]
        self._table.headers = headers
        self._table.items = items

        filter_bar_children = self._build_filter_controls()
        reset_btn = self._filter_bar.children[-1]
        self._filter_bar.children = filter_bar_children + [reset_btn]

        self._chip_row.children = []

    @property
    def filtered_df(self) -> pd.DataFrame:
        return self._filtered_df().reset_index(drop=True)

    @staticmethod
    def _fmt(val) -> str:
        try:
            f = float(val)
            if f == int(f):
                return str(int(f))
            return str(f)
        except (ValueError, TypeError):
            return str(val)

    @staticmethod
    def _sorted_unique(str_vals) -> list:
        vals = list(str_vals)
        try:
            return sorted(vals, key=lambda x: int(x))
        except (ValueError, TypeError):
            pass
        try:
            return sorted(vals, key=lambda x: float(x))
        except (ValueError, TypeError):
            pass
        return sorted(vals)

    def _build_table(self) -> v.DataTable:
        headers = [
            {"text": col, "value": col, "sortable": True}
            for col in self._df.columns
        ]
        items = [{k: self._fmt(val) for k, val in row.items()}
                 for row in self._df.to_dict(orient="records")]

        large = len(items) > 500
        return v.DataTable(
            headers=headers,
            items=items,
            hide_default_footer=not large,
            disable_pagination=not large,
            items_per_page=50 if large else -1,
            footer_props={'items-per-page-options': [25, 50, 100, 200, -1]} if large else {},
            fixed_header=True,
            height=self._table_height,
            dense=True,
            class_="elevation-2",
        )

    MAX_FILTER_UNIQUE = 100

    def _build_filter_controls(self) -> list:
        children = []
        self._filter_menus = []
        self._filterable_columns = []

        for col in self._df.columns:
            self._checkbox_map[col] = {}

            unique_vals = self._sorted_unique(self._df[col].map(self._fmt).unique())

            if len(unique_vals) > self.MAX_FILTER_UNIQUE:
                continue

            self._filterable_columns.append(col)
            list_items = self._make_list_items(col, unique_vals)

            menu = v.Menu(
                v_model=False,
                close_on_content_click=False,
                offset_y=True,
                min_width="180",
                children=[v.List(children=list_items, dense=True)],
            )
            self._menu_map[col] = menu

            btn = v.Btn(
                text=True,
                small=True,
                class_="text-capitalize mr-1",
                children=[col, v.Icon(right=True, children=["mdi-filter-variant"])],
            )

            def make_toggle(m):
                def handler(widget, event, data):
                    m.v_model = not m.v_model
                return handler

            btn.on_event("click", make_toggle(menu))

            self._filter_menus.append(menu)
            children.append(btn)
            children.append(menu)

        return children

    def _make_list_items(self, col: str, unique_vals: list) -> list:
        new_map = {}
        list_items = []

        existing_sa = self._select_all_map.get(col)
        if existing_sa is not None:
            sa_cb = existing_sa
        else:
            sa_cb = v.Checkbox(
                v_model=False,
                label="Select All",
                dense=True,
                hide_details=True,
                indeterminate=False,
                class_="ma-0 pa-0 font-weight-bold",
            )
            sa_cb.observe(self._make_select_all_handler(col), names="v_model")
            self._select_all_map[col] = sa_cb
        list_items.append(
            v.ListItem(children=[v.ListItemAction(children=[sa_cb])])
        )

        for val in unique_vals:
            existing = self._checkbox_map.get(col, {}).get(val)
            if existing is not None:
                cb = existing
            else:
                cb = v.Checkbox(
                    v_model=False,
                    label=val,
                    dense=True,
                    hide_details=True,
                    class_="ma-0 pa-0",
                )
                cb.observe(self._make_checkbox_handler(col, val), names="v_model")
            new_map[val] = cb
            list_items.append(
                v.ListItem(children=[v.ListItemAction(children=[cb])])
            )

        self._checkbox_map[col] = new_map
        return list_items

    def _filtered_df(self, exclude_col: str = None) -> pd.DataFrame:
        mask = pd.Series([True] * len(self._df), index=self._df.index)
        for col, selected in self._active_filters.items():
            if col == exclude_col:
                continue
            if selected:
                mask &= self._df[col].map(self._fmt).isin(selected)
        return self._df[mask]

    def _filtered_items(self) -> list:
        filtered = self._filtered_df()
        return [{k: self._fmt(val) for k, val in row.items()}
                for row in filtered.to_dict(orient="records")]

    def _refresh(self):
        self._table.items = self._filtered_items()

        for col in self._df.columns:
            available = self._sorted_unique(self._filtered_df(exclude_col=col)[col].map(self._fmt).unique())
            list_items = self._make_list_items(col, available)
            self._menu_map[col].children[0].children = list_items

        chips = []
        for col, selected in self._active_filters.items():
            for val in self._sorted_unique(selected):
                chip = v.Chip(
                    close=True,
                    small=True,
                    class_="ma-1",
                    children=[f"{col}: {val}"],
                )

                def make_close_handler(c, sv):
                    def handler(widget, event, data):
                        self._active_filters[c].discard(sv)
                        self._sync_checkbox(c, sv, False)
                        self._refresh()
                    return handler

                chip.on_event("click:close", make_close_handler(col, val))
                chips.append(chip)

        self._chip_row.children = chips

        if self._on_filter_change is not None:
            try:
                self._on_filter_change()
            except Exception:
                pass

    def _make_checkbox_handler(self, col: str, val: str):
        def handler(change):
            if change["new"]:
                self._active_filters[col].add(val)
            else:
                self._active_filters[col].discard(val)
            self._update_select_all_state(col)
            self._refresh()
        return handler

    def _sync_checkbox(self, col: str, val: str, checked: bool):
        cb = self._checkbox_map.get(col, {}).get(val)
        if cb is not None:
            cb.unobserve_all()
            cb.v_model = checked
            cb.observe(self._make_checkbox_handler(col, val), names="v_model")

    def _make_select_all_handler(self, col: str):
        def handler(change):
            if change["new"] is True:
                for val in self._checkbox_map.get(col, {}):
                    self._sync_checkbox(col, val, True)
                    self._active_filters[col].add(val)
            else:
                for val in self._checkbox_map.get(col, {}):
                    self._sync_checkbox(col, val, False)
                self._active_filters[col] = set()
            self._refresh()
        return handler

    def _sync_select_all(self, col: str, checked: bool, indeterminate: bool):
        cb = self._select_all_map.get(col)
        if cb is not None:
            cb.unobserve_all()
            cb.v_model = checked
            cb.indeterminate = indeterminate
            cb.observe(self._make_select_all_handler(col), names="v_model")

    def _update_select_all_state(self, col: str):
        available_vals = set(self._checkbox_map.get(col, {}).keys())
        active = self._active_filters.get(col, set())
        n_available = len(available_vals)
        n_checked = len(active & available_vals)

        if n_available == 0 or n_checked == 0:
            self._sync_select_all(col, False, False)
        elif n_checked == n_available:
            self._sync_select_all(col, True, False)
        else:
            self._sync_select_all(col, False, True)

def _apply_transforms(df, transforms) -> "pd.DataFrame":
    out = df
    for t in transforms or []:
        kind = t.get("type")
        col = t.get("column")
        if kind == "sort":
            desc = t.get("desc", False)
            out = out.sort_values(by=[col], ascending=not desc)
        elif kind == "filter":
            op = t.get("operator")
            value = t.get("value")
            s = out[col]
            if op == "<":
                out = out[s < value]
            elif op == ">":
                out = out[s > value]
            elif op == "=":
                out = out[s == value]
            elif op == "<=":
                out = out[s <= value]
            elif op == ">=":
                out = out[s >= value]
            elif op == "!=":
                out = out[s != value]
            elif op == "empty":
                out = out[s.isna()]
            elif op == "notempty":
                out = out[s.notna()]
            elif op == "in":
                out = out[s.isin(pd.Series(value, dtype=s.dtype))]
            elif op == "between":
                out = out[s.between(value[0], value[1])]
            elif op == "startswith":
                out = out[s.astype(str).str.startswith(value, na=False)]
            elif op == "endswith":
                out = out[s.astype(str).str.endswith(value, na=False)]
            elif op in ("contains", "stringContains"):
                out = out[s.astype(str).str.contains(value, na=False)]
            elif op == "!contains":
                out = out[~s.astype(str).str.contains(value, na=False)]
            elif op == "isOnSameDay":
                out = out[pd.to_datetime(s).dt.date == pd.to_datetime(value).date()]
            else:
                raise ValueError(f"Unrecognised filter operator '{op}'")
    return out

class GridTable:

    PREVIEW_ROWS = 10000
    MODE_LABELS = {"full": "Preview", "preview": "Load full data"}

    def __init__(self, df, on_filter_change=None, table_height="500px",
                 preview_rows=None):
        if _POLARS_AVAILABLE and isinstance(df, pl.DataFrame):
            df = _polars_to_pandas(df)
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"df must be a pandas or polars DataFrame, got {type(df)}")

        self._full_df = df.copy()
        self._on_filter_change = on_filter_change
        self._table_height = table_height
        self._preview_rows = preview_rows or self.PREVIEW_ROWS
        self._mode = "preview"
        self._df = self._full_df.head(self._preview_rows).copy()
        self._view_ops: list = []
        self._view_columns = list(self._df.columns)

        self.grid = DataGrid(self._df, layout={"height": self._table_height})
        self.grid.observe(self._on_transforms_changed, names="_transforms")

        self.mode_button = v.Btn(
            children=[self.MODE_LABELS[self._mode]],
            small=True,
            outlined=True,
            color="primary",
            class_="ml-2",
        )
        self.mode_button.on_event("click", lambda *_: self.toggle_mode())

        self._count_label = v.Html(tag="span", children=[self._count_text()])
        toolbar = widgets.HBox(
            [self.mode_button, self._count_label],
            layout=widgets.Layout(align_items="center", margin="4px 0"),
        )

        self.widget = widgets.VBox(
            [toolbar, self.grid],
            layout=widgets.Layout(width="100%"),
        )
        self.tab = widgets.Tab(
            children=[self.widget],
            layout=widgets.Layout(width="100%"),
        )
        self.tab.set_title(0, "Data Table")

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def view_columns(self) -> list:
        return list(self._view_columns)

    def _transform_list(self) -> list:
        t = self.grid._transforms
        if isinstance(t, pd.DataFrame):
            return t.to_dict("records")
        return t or []

    @property
    def filtered_df(self) -> pd.DataFrame:
        if self._view_ops:
            from viztable.llm.tableops import apply_table_ops
            return apply_table_ops(self._view_ops, self._full_df).reset_index(drop=True)
        return _apply_transforms(self._full_df, self._transform_list()).reset_index(drop=True)

    @property
    def active_filters(self) -> dict:
        out: dict = {}
        for t in self._transform_list():
            if t.get("type") != "filter":
                continue
            op = t.get("operator")
            col = t.get("column")
            if op == "=":
                out.setdefault(col, set()).add(t.get("value"))
            elif op == "in":
                out.setdefault(col, set()).update(t.get("value") or [])
        return out

    def toggle_mode(self):
        self.set_mode("preview" if self._mode == "full" else "full")

    def set_mode(self, mode: str) -> None:
        if mode not in ("full", "preview"):
            raise ValueError(f"mode must be 'full' or 'preview'; got {mode!r}")
        if mode == self._mode:
            return
        self._mode = mode
        self._reload_slice()

    def reset_filters(self):
        self.grid.transform([])

    def apply_ops(self, ops) -> None:
        self._view_ops = list(self._view_ops) + list(ops)
        self._reload_slice()

    def clear_ops(self) -> None:
        self._view_ops = []
        self._reload_slice()

    def reload_df(self, df) -> None:
        if _POLARS_AVAILABLE and isinstance(df, pl.DataFrame):
            df = _polars_to_pandas(df)
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"df must be a pandas or polars DataFrame, got {type(df)}")
        self._full_df = df.copy()
        self._view_ops = []
        self._reload_slice()

    def _display_frame(self):
        if self._view_ops:
            from viztable.llm.tableops import apply_table_ops
            return apply_table_ops(self._view_ops, self._full_df)
        return self._df

    def _reload_slice(self):
        self._df = (self._full_df if self._mode == "full"
                    else self._full_df.head(self._preview_rows).copy())
        frame = self._display_frame()
        self._view_columns = list(frame.columns)
        self.grid.data = frame
        self.grid.transform([])
        self.mode_button.children = [self.MODE_LABELS[self._mode]]
        self._count_label.children = [self._count_text()]
        self._fire_filter_change()

    def _count_text(self) -> str:
        if self._view_ops:
            return f"{len(self._display_frame()):,} rows (AI view)"
        return (f"{len(self._df):,} rows"
                + (" (preview)" if self._mode == "preview" else ""))

    def _on_transforms_changed(self, change):
        self._count_label.children = [self._count_text()]
        self._fire_filter_change()

    def _fire_filter_change(self):
        if self._on_filter_change is not None:
            try:
                self._on_filter_change()
            except Exception:
                pass
