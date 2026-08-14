# Split Plots as Tabs Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** When a Split column is selected in the dashboard, render each split plot into its own ipyvuetify tab instead of stacking them vertically.

**Architecture:** Add a `_build_split_tabs()` helper method to `VizTableDashboard` that renders each split-value plot into a `widgets.Output`, then wraps them all in a `v.Tabs` / `v.TabItem` layout. The `_on_load_plot()` method's split branch is updated to call this helper. The no-split path is unchanged.

**Tech Stack:** Python, ipyvuetify (`v.Tabs`, `v.Tab`, `v.TabItem`), ipywidgets (`widgets.Output`), panel/hvplot, seaborn, matplotlib.

---

### Task 1: Add `_build_split_tabs()` helper method

**Files:**
- Modify: `viztable/dashboard.py` (add method after `_show_error`, around line 877)

**Context:**
- The dashboard uses `ipyvuetify` for all UI components.
- `v.Tabs` requires: a `v_model` (index of active tab), a list of `v.Tab` children (headers), and a list of `v.TabItem` children (content panels).
- Each `v.Tab` must have a matching `v.TabItem` — they are matched by position.
- Plot content for each split value goes into a `widgets.Output` placed inside a `v.TabItem`.
- The `_do_plot(data, **kw)` dispatch logic already handles all backends; it just needs to be called inside the correct `Output` context.

**Step 1: Add the helper method**

Insert this method into `VizTableDashboard`, just before the `display()` method at line 879:

```python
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
    import ipyvuetify as v
    import ipywidgets as widgets

    unique_values = df_filtered[split].unique()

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
            except Exception as e:
                import traceback as _tb
                print(f"Error plotting {label}:\n{_tb.format_exc()}")

        tab_headers.append(v.Tab(children=[label]))
        tab_items.append(v.TabItem(children=[out]))

    tabs = v.Tabs(
        v_model=0,
        children=tab_headers + tab_items,
        color='primary',
        slider_color='primary',
    )

    return tabs
```

**Step 2: Verify the method is syntactically correct**

```bash
python -c "import viztable.dashboard; print('OK')"
```

Expected: `OK` (no import errors).

---

### Task 2: Update `_on_load_plot` to use tabs for split

**Files:**
- Modify: `viztable/dashboard.py:842-847`

**Context:**
The current split branch (lines 842–845) is:

```python
if split and split in df_filtered.columns:
    for value in df_filtered[split].unique():
        subset = df_filtered[df_filtered[split] == value].copy()
        _do_plot(subset, **plot_kwargs)
else:
    _do_plot(df_filtered, **plot_kwargs)
```

This stacks plots vertically inside `self.output_widget`. Replace the `if split …` branch so it calls `_build_split_tabs` and displays the returned widget.

**Step 1: Replace the split branch**

Change the split branch from:

```python
                if split and split in df_filtered.columns:
                    for value in df_filtered[split].unique():
                        subset = df_filtered[df_filtered[split] == value].copy()
                        _do_plot(subset, **plot_kwargs)
                else:
                    _do_plot(df_filtered, **plot_kwargs)
```

To:

```python
                if split and split in df_filtered.columns:
                    tabs_widget = self._build_split_tabs(
                        df_filtered, split, plot_kwargs, _do_plot
                    )
                    display(tabs_widget)
                else:
                    _do_plot(df_filtered, **plot_kwargs)
```

**Step 2: Verify import sanity**

```bash
python -c "import viztable.dashboard; print('OK')"
```

Expected: `OK`.

---

### Task 3: Manual smoke-test in Jupyter

**Files:** none (test only)

**Step 1: Open the example notebook**

```bash
jupyter notebook example_voila_dashboard.ipynb
```

Or start a plain Jupyter session and run:

```python
from viztable.dashboard import VizTableDashboard
d = VizTableDashboard('summary_t2m.csv')
d.display()
```

**Step 2: Test the split tab behaviour**

1. Select any numeric column for X and Y.
2. Set **Split** to a categorical column with 2–5 unique values.
3. Click **Load Plot**.
4. Confirm: a tabbed layout appears with one tab per unique split value, each labelled `"<split_col>: <value>"`.
5. Click through each tab and confirm the correct subset of data is shown.

**Step 3: Test no-split path is unchanged**

1. Clear the Split selector.
2. Click **Load Plot**.
3. Confirm: a single plot renders as before (no tabs).

**Step 4: Test with hvplot, seaborn, and matplotlib backends**

Repeat Steps 2–3 for each backend to confirm tabs work for all three.

---

### Task 4: Commit

```bash
git add viztable/dashboard.py
git commit -m "feat: display split plots in ipyvuetify tabs"
```
