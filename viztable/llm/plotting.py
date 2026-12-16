from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from viztable.llm.semantics import get_semantics

logger = logging.getLogger(__name__)

_OPTIONAL_COLUMN_PARAMS = ("hue", "col", "row", "split")

_X_ONLY_KINDS = ("hist", "kde", "ecdf")

_CATEGORICAL_X_KINDS = ("bar", "point", "strip", "swarm", "violin", "box")

_HUE_OVERLOAD = 8

class PlotSpec:

    __slots__ = ("ok", "params", "reason", "error")

    def __init__(
        self,
        ok: bool,
        params: Optional[Dict[str, Any]] = None,
        reason: str = "",
        error: str = "",
    ):
        self.ok = ok
        self.params = params or {}
        self.reason = reason
        self.error = error

    def __repr__(self) -> str:
        if self.ok:
            return f"PlotSpec(ok=True, params={self.params!r})"
        return f"PlotSpec(ok=False, error={self.error!r})"

def _extract_json(text: str) -> Optional[dict]:
    if not text:
        return None

    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)

    try:
        parsed = json.loads(text.strip())
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    parsed = json.loads(text[start:i + 1])
                    return parsed if isinstance(parsed, dict) else None
                except json.JSONDecodeError:
                    return None
    return None

def validate_spec(
    raw: dict,
    numeric_columns: Sequence[str],
    all_columns: Sequence[str],
    reachable_backends: Sequence[str],
    require_xy: bool = True,
) -> PlotSpec:
    from viztable.dashboard import kinds_for_backend

    if not isinstance(raw, dict):
        return PlotSpec(False, error="response was not a JSON object")

    params: Dict[str, Any] = {}
    numeric_set = set(numeric_columns)
    all_set = set(all_columns)

    backend = raw.get("backend")
    if backend is not None:
        backend = str(backend).strip()
        if backend not in reachable_backends:
            return PlotSpec(
                False,
                error=(
                    f"backend {backend!r} is not selectable. "
                    f"Available: {', '.join(reachable_backends)}"
                ),
            )
        params["backend"] = backend

    kind_probe = str(raw.get("kind", "")).strip().lower()
    for axis in ("x", "y"):
        val = raw.get(axis)
        if val is None or (isinstance(val, str) and not val.strip()):
            if require_xy and axis == "x":
                return PlotSpec(False, error="no x column proposed")
            continue
        val = str(val).strip()
        if val in numeric_set:
            params[axis] = val
        elif axis == "x" and kind_probe in _CATEGORICAL_X_KINDS and val in all_set:
            params[axis] = val
        elif val in all_set:
            return PlotSpec(
                False,
                error=(
                    f"{axis}={val!r} is not numeric; "
                    f"{axis} must be one of: {', '.join(sorted(numeric_set))}"
                ),
            )
        else:
            return PlotSpec(False, error=f"{axis}={val!r} is not a column in the data")

    if require_xy and "y" not in params and kind_probe not in _X_ONLY_KINDS:
        return PlotSpec(False, error="no y column proposed")

    for key in _OPTIONAL_COLUMN_PARAMS:
        val = raw.get(key)
        if val is None:
            continue
        if isinstance(val, str) and not val.strip():
            continue
        val = str(val).strip()
        if val.lower() in ("none", "null"):
            continue
        if val not in all_set:
            return PlotSpec(False, error=f"{key}={val!r} is not a column in the data")
        params[key] = val

    kind = raw.get("kind")
    if kind is not None:
        kind = str(kind).strip().lower()
        effective_backend = params.get("backend") or raw.get("_current_backend")
        if effective_backend:
            legal = kinds_for_backend(effective_backend)
            if kind not in legal:
                return PlotSpec(
                    False,
                    error=(
                        f"kind={kind!r} is not supported by backend "
                        f"{effective_backend!r}. Supported: {', '.join(legal)}"
                    ),
                )
        params["kind"] = kind

    if "sharey" in raw:
        val = raw["sharey"]
        if isinstance(val, bool):
            params["sharey"] = val
        elif isinstance(val, str):
            params["sharey"] = val.strip().lower() in ("true", "yes", "1")

    _ADV_BOOLS = ("logx", "logy", "grid")
    for key in _ADV_BOOLS:
        if key in raw:
            val = raw[key]
            if isinstance(val, bool):
                params[key] = val
            elif isinstance(val, str):
                params[key] = val.strip().lower() in ("true", "yes", "1")

    _ADV_FLOATS = {
        "linewidth": (0.5, 5.0),
        "marker_size": (2, 20),
        "alpha": (0.1, 1.0),
        "subplot_aspect": (0.3, 1.5),
    }
    for key, (lo, hi) in _ADV_FLOATS.items():
        if key in raw:
            try:
                val = float(raw[key])
                params[key] = max(lo, min(hi, val))
            except (TypeError, ValueError):
                pass

    if "suptitle" in raw and raw["suptitle"]:
        params["suptitle"] = str(raw["suptitle"])
    if "xlabel" in raw and raw["xlabel"]:
        params["xlabel"] = str(raw["xlabel"])
    if "ylabel" in raw and raw["ylabel"]:
        params["ylabel"] = str(raw["ylabel"])

    if "palette" in raw and raw["palette"]:
        params["palette"] = str(raw["palette"])

    if "ci" in raw:
        val = raw["ci"]
        if val in (None, False, "", "none", "None"):
            params["ci"] = ""
        elif str(val) in ("68", "95", "99", "sd"):
            params["ci"] = str(val)

    for key in ("xlim", "ylim"):
        if key in raw:
            val = raw[key]
            if isinstance(val, (list, tuple)) and len(val) == 2:
                try:
                    params[key] = (float(val[0]), float(val[1]))
                except (TypeError, ValueError):
                    pass

    if not params:
        return PlotSpec(False, error="no usable parameters in response")

    return PlotSpec(True, params=params)

def _columns_block(df: pd.DataFrame, columns: Sequence[str]) -> str:
    lines = []
    for col in columns:
        if col not in df.columns:
            continue
        try:
            nunique = int(df[col].nunique(dropna=True))
        except Exception:
            nunique = -1
        lines.append(f"  - {col} (dtype={df[col].dtype}, {nunique} unique)")
    return "\n".join(lines)

def _vocabulary_block(
    numeric_columns: Sequence[str],
    all_columns: Sequence[str],
    reachable_backends: Sequence[str],
) -> str:
    from viztable.dashboard import kinds_for_backend

    kinds_lines = [
        f"  - {b}: {', '.join(kinds_for_backend(b))}" for b in reachable_backends
    ]
    return (
        "Parameter vocabulary:\n"
        f'  "x", "y"                  must be numeric columns: '
        f'{", ".join(numeric_columns)}\n'
        f'  "hue", "col", "row", "split"  any column: {", ".join(all_columns)}\n'
        f'  "backend"                 one of: {", ".join(reachable_backends)}\n'
        f'  "sharey"                  true or false\n'
        '  "kind"                    depends on backend:\n'
        + "\n".join(kinds_lines)
        + "\n\nMeaning of the grouping parameters:\n"
        '  "hue"   overlays groups in the same axes (use for few groups)\n'
        '  "col"   splits into side-by-side subplots\n'
        '  "row"   splits into stacked subplots\n'
        '  "split" splits into separate selectable figures (use for many groups)\n'
        '\nAdvanced options (all optional, include only when the user asks):\n'
        '  "suptitle"        plot title string\n'
        '  "xlabel", "ylabel"  axis label strings\n'
        '  "linewidth"       0.5–5.0 (default 1.5)\n'
        '  "marker_size"     2–20 (default 8)\n'
        '  "alpha"           0.1–1.0 (transparency, default 1.0)\n'
        '  "logx", "logy"    true/false — logarithmic scale\n'
        '  "grid"            true/false — background grid (default true)\n'
        '  "xlim", "ylim"    [min, max] arrays — axis limits\n'
        '  "palette"         colour palette name (e.g. "tab10", "viridis", "Set2")\n'
        '  "subplot_aspect"  0.3–1.5 — height/width ratio per subplot (default 0.6)\n'
        '  "ci"              "68", "95", "99" or "sd" — seaborn confidence interval\n'
    )

def _build_suggest_prompt(
    df: pd.DataFrame,
    request: str,
    numeric_columns: Sequence[str],
    all_columns: Sequence[str],
    reachable_backends: Sequence[str],
    semantics_desc: str,
) -> str:
    return (
        "Choose plot parameters for a plotting dashboard.\n\n"
        "Dataset columns:\n"
        f"{_columns_block(df, all_columns)}\n\n"
        "Column semantics:\n"
        f"{semantics_desc}\n\n"
        f"{_vocabulary_block(numeric_columns, all_columns, reachable_backends)}\n"
        f"User request: {request}\n\n"
        "Respond with ONLY a JSON object of plot parameters, no prose and no "
        'code fence. Always include "x", "y", "kind" and "backend". Include '
        '"hue", "col", "row", "split" or "sharey" only when they help.\n\n'
        "Example shape:\n"
        '{"x": "lead_hours", "y": "rmse", "hue": "model", '
        '"kind": "line_marker", "backend": "seaborn", "sharey": true}'
    )

def suggest_plot(
    llm,
    df: pd.DataFrame,
    request: str,
    numeric_columns: Sequence[str],
    all_columns: Sequence[str],
    reachable_backends: Sequence[str],
    retry: bool = True,
) -> PlotSpec:
    if llm is None:
        return PlotSpec(False, error="no LLM configured")
    if not request or not request.strip():
        return PlotSpec(False, error="describe the plot you want first")

    try:
        semantics_desc = get_semantics(df, llm).describe()
    except Exception:
        semantics_desc = "(unavailable)"

    prompt = _build_suggest_prompt(
        df, request.strip(), numeric_columns, all_columns,
        reachable_backends, semantics_desc,
    )

    for attempt in (1, 2):
        try:
            response = llm.invoke(prompt)
            text = response.content if hasattr(response, "content") else str(response)
        except Exception as exc:
            return PlotSpec(False, error=f"LLM call failed: {exc}")

        raw = _extract_json(text)
        if raw is None:
            spec = PlotSpec(False, error="could not parse a plot spec from the response")
        else:
            spec = validate_spec(
                raw, numeric_columns, all_columns, reachable_backends,
                require_xy=True,
            )

        if spec.ok or not retry or attempt == 2:
            return spec

        logger.info("[plotting] spec rejected (%s); retrying", spec.error)
        prompt = (
            f"{prompt}\n\n"
            f"Your previous response was rejected: {spec.error}\n"
            "Respond again with ONLY a corrected JSON object."
        )

    return spec

def _cardinality_block(df: pd.DataFrame, params: Dict[str, Any]) -> str:
    lines = []
    for key in ("hue", "col", "row", "split", "x"):
        col = params.get(key)
        if not col or col not in df.columns:
            continue
        try:
            nunique = int(df[col].nunique(dropna=True))
        except Exception:
            continue
        note = ""
        if key == "hue" and nunique > _HUE_OVERLOAD:
            note = "  <-- many overlaid groups, likely unreadable"
        lines.append(f"  {key}={col}: {nunique} distinct values{note}")
    return "\n".join(lines) if lines else "  (no grouping columns in use)"

def critique_plot(
    llm,
    df: pd.DataFrame,
    current_params: Dict[str, Any],
    current_backend: str,
    numeric_columns: Sequence[str],
    all_columns: Sequence[str],
    reachable_backends: Sequence[str],
) -> PlotSpec:
    if llm is None:
        return PlotSpec(False, error="no LLM configured")
    if not current_params.get("x") or not current_params.get("y"):
        return PlotSpec(False, error="draw a plot first, then ask for a suggestion")

    try:
        semantics_desc = get_semantics(df, llm).describe()
    except Exception:
        semantics_desc = "(unavailable)"

    shown = dict(current_params)
    shown["backend"] = current_backend

    prompt = (
        "Review a plot configuration and suggest at most one improvement to "
        "readability.\n\n"
        "Current configuration:\n"
        f"{json.dumps(shown, indent=2, default=str)}\n\n"
        "Cardinality of columns in use:\n"
        f"{_cardinality_block(df, current_params)}\n\n"
        "Column semantics:\n"
        f"{semantics_desc}\n\n"
        f"{_vocabulary_block(numeric_columns, all_columns, reachable_backends)}\n"
        "Consider only these failure modes:\n"
        "  - too many overlaid hue groups (facet with col/row or use split)\n"
        "  - a plot kind poorly suited to the data\n"
        "  - sharey=false when facets show the same metric and should be "
        "visually comparable\n\n"
        "Respond with ONLY a JSON object, no prose and no code fence:\n"
        '  "reason"  one short sentence explaining the change\n'
        "  plus ONLY the parameters that should change\n\n"
        'If the configuration is already good, respond exactly: {"reason": "ok"}\n\n'
        "Example shape:\n"
        '{"reason": "hue=model has 12 values; faceting is more readable.", '
        '"hue": null, "col": "model"}'
    )

    try:
        response = llm.invoke(prompt)
        text = response.content if hasattr(response, "content") else str(response)
    except Exception as exc:
        return PlotSpec(False, error=f"LLM call failed: {exc}")

    raw = _extract_json(text)
    if raw is None:
        return PlotSpec(False, error="could not parse a suggestion from the response")

    reason = str(raw.pop("reason", "")).strip()

    cleared = [
        k for k in _OPTIONAL_COLUMN_PARAMS
        if k in raw and (raw[k] is None or str(raw[k]).strip().lower() in ("none", "null"))
    ]
    for k in cleared:
        raw.pop(k)

    if reason.lower() in ("ok", "none", "no change") and not raw and not cleared:
        return PlotSpec(False, error="the current plot already looks reasonable")

    if not raw and not cleared:
        return PlotSpec(False, error="no concrete change proposed")

    raw.setdefault("_current_backend", current_backend)

    spec = validate_spec(
        raw, numeric_columns, all_columns, reachable_backends, require_xy=False,
    )
    if not spec.ok:
        return spec

    for k in cleared:
        spec.params[k] = None

    spec.reason = reason
    return spec
