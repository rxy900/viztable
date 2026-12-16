from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field as _field
from typing import Any, Optional, Sequence

from viztable.llm.compute import (
    _ALLOWED_AGG_FUNCS,
    _ALLOWED_FILTER_OPS,
    _MAX_LIMIT,
)

logger = logging.getLogger(__name__)

_TABLE_FILTER_OPS = frozenset(_ALLOWED_FILTER_OPS) | frozenset({
    "contains", "not_contains", "between", "empty", "not_empty",
})

_OP_TYPES = frozenset({
    "filter", "sort", "topk", "select", "rename", "derive", "group",
})

@dataclass
class TableSpec:
    ok: bool
    ops: list = _field(default_factory=list)
    reason: str = ""
    error: str = ""

    def __bool__(self) -> bool:
        return self.ok

def _valid_identifier(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(name)))

def validate_table_ops(
    raw: Any,
    all_columns: Sequence[str],
    numeric_columns: Sequence[str],
    categorical_columns: Sequence[str],
) -> TableSpec:
    all_set = set(all_columns)
    num_set = set(numeric_columns)
    cat_set = set(categorical_columns)

    if not isinstance(raw, dict) or "ops" not in raw:
        return TableSpec(False, error="response must be a JSON object with an 'ops' list")
    ops_raw = raw["ops"]
    if not isinstance(ops_raw, list):
        return TableSpec(False, error="'ops' must be a list")
    if not ops_raw:
        return TableSpec(True, ops=[], reason=str(raw.get("reason") or "no operations"))

    ops: list = []
    for i, item in enumerate(ops_raw):
        if not isinstance(item, dict):
            return TableSpec(False, error=f"operation {i} is not an object")
        op = item.get("op")
        if op not in _OP_TYPES:
            return TableSpec(
                False,
                error=f"operation {i}: unknown type {op!r}. "
                      f"Allowed: {', '.join(sorted(_OP_TYPES))}",
            )

        label = f"op {i} ({op})"

        def _col(item, key="column", optional=False):
            c = item.get(key)
            if c is None or (isinstance(c, str) and not c.strip()):
                return (True, None) if optional else (False, None)
            c = str(c).strip()
            if c.lower() in ("none", "null"):
                return (True, None) if optional else (False, None)
            if c not in all_set:
                return (False, f"{label}: {key} {c!r} is not a column in the data")
            return (True, c)

        if op == "filter":
            ok, col = _col(item)
            if not ok:
                return TableSpec(False, error=col)
            if col is None:
                return TableSpec(False, error=f"{label}: missing 'column'")
            operator = item.get("operator")
            if operator not in _TABLE_FILTER_OPS:
                return TableSpec(
                    False,
                    error=f"{label}: operator {operator!r} not allowed. "
                          f"Allowed: {', '.join(sorted(_TABLE_FILTER_OPS))}",
                )
            val = item.get("value")
            if operator in ("in", "not_in") and not isinstance(val, list):
                return TableSpec(False, error=f"{label}: operator {operator!r} needs a 'value' list")
            if operator == "between" and not (isinstance(val, (list, tuple)) and len(val) == 2):
                return TableSpec(False, error=f"{label}: operator 'between' needs a 2-element 'value' list")
            if operator in ("empty", "not_empty"):
                val = None
            if col in num_set and operator in _ALLOWED_FILTER_OPS and isinstance(val, (list,)):
                pass
            ops.append({"op": "filter", "column": col, "operator": operator, "value": val})

        elif op == "sort":
            ok, col = _col(item)
            if not ok:
                return TableSpec(False, error=col)
            ops.append({"op": "sort", "column": col, "desc": bool(item.get("desc", False))})

        elif op == "topk":
            ok, col = _col(item)
            if not ok:
                return TableSpec(False, error=col)
            k = item.get("k")
            if not isinstance(k, int) or k < 1 or k > _MAX_LIMIT:
                return TableSpec(False, error=f"{label}: 'k' must be an int in 1..{_MAX_LIMIT}")
            ops.append({"op": "topk", "column": col, "k": k,
                        "desc": bool(item.get("desc", True))})

        elif op == "select":
            cols = item.get("columns")
            if not isinstance(cols, list) or not cols:
                return TableSpec(False, error=f"{label}: 'columns' must be a non-empty list")
            sel = []
            for c in cols:
                c = str(c).strip()
                if c not in all_set:
                    return TableSpec(False, error=f"{label}: column {c!r} not in the data")
                sel.append(c)
            ops.append({"op": "select", "columns": sel})
            all_set = set(sel)

        elif op == "rename":
            ok, col = _col(item)
            if not ok:
                return TableSpec(False, error=col)
            to = item.get("to")
            if not isinstance(to, str) or not _valid_identifier(to):
                return TableSpec(False, error=f"{label}: 'to' must be a plain identifier")
            if to in all_set:
                return TableSpec(False, error=f"{label}: '{to}' already exists as a column")
            ops.append({"op": "rename", "column": col, "to": to})
            all_set.discard(col)
            all_set.add(to)

        elif op == "derive":
            new = item.get("column")
            if not isinstance(new, str) or not _valid_identifier(new):
                return TableSpec(False, error=f"{label}: 'column' must be a new identifier")
            if new in all_set:
                return TableSpec(False, error=f"{label}: '{new}' already exists")
            expr = str(item.get("expression", "")).strip()
            if not expr:
                return TableSpec(False, error=f"{label}: 'expression' is required")
            ops.append({"op": "derive", "column": new, "expression": expr})
            all_set.add(new)

        elif op == "group":
            ok, col = _col(item)
            if not ok:
                return TableSpec(False, error=col)
            agg = item.get("agg") or {}
            agg_out = {}
            if not isinstance(agg, dict):
                return TableSpec(False, error=f"{label}: 'agg' must be an object")
            for acol, func in agg.items():
                acol = str(acol).strip()
                if acol not in all_set:
                    return TableSpec(False, error=f"{label}: agg column {acol!r} not in the data")
                if acol == col:
                    return TableSpec(False, error=f"{label}: agg column must differ from the group column")
                func = str(func).strip()
                if func not in _ALLOWED_AGG_FUNCS:
                    return TableSpec(
                        False,
                        error=f"{label}: agg function {func!r} not allowed. "
                              f"Allowed: {', '.join(sorted(_ALLOWED_AGG_FUNCS))}",
                    )
                agg_out[acol] = func
            ops.append({"op": "group", "column": col, "agg": agg_out})
            out_cols = {col}
            out_cols.update(agg_out.keys())
            if not agg_out:
                out_cols.add("count")
            all_set = out_cols

        else:
            return TableSpec(False, error=f"unhandled op {op!r}")

    return TableSpec(True, ops=ops, reason=str(raw.get("reason") or ""))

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

_BIN_OPS = {"+": lambda a, b: a + b,
            "-": lambda a, b: a - b,
            "*": lambda a, b: a * b,
            "/": lambda a, b: a / b}

_AGG_ALIAS = {"len": "size", "n_unique": "nunique"}

def _eval_derive(expression: str, df, new_column: str):
    for op, fn in _BIN_OPS.items():
        if op in expression:
            left, _, right = expression.partition(op)
            a, b = left.strip(), right.strip()
            if a in df.columns and b in df.columns:
                return fn(df[a], df[b])
    raise ValueError(
        f"derive '{new_column}' expression must be 'colA {chr(43)} {chr(97)} {chr(42)} {chr(47)} colB' "
        f"over existing columns; got {expression!r}"
    )

def _build_agg(agg: dict) -> dict:
    out = {}
    for col, func in (agg or {}).items():
        if func in ("null_count", "mode"):
            out[col] = (lambda s: s.isna().sum()) if func == "null_count" else (
                lambda s: (s.mode().iloc[0]
                           if len(s.mode()) else None)
            )
        else:
            out[col] = _AGG_ALIAS.get(func, func)
    return out

def apply_table_ops(ops, df):
    out = df
    for op in ops or []:
        t = op.get("op")
        if t == "filter":
            col, oper, val = op["column"], op["operator"], op.get("value")
            s = out[col]
            if oper == "==":
                mask = s == val
            elif oper == "!=":
                mask = s.notna() & (s != val)
            elif oper == ">":
                mask = s > val
            elif oper == "<":
                mask = s < val
            elif oper == ">=":
                mask = s >= val
            elif oper == "<=":
                mask = s <= val
            elif oper == "in":
                mask = s.isin(val)
            elif oper == "not_in":
                mask = s.notna() & ~s.isin(val)
            elif oper == "between":
                mask = (s >= val[0]) & (s <= val[1])
            elif oper == "contains":
                mask = s.astype(str).str.contains(str(val), na=False)
            elif oper == "not_contains":
                mask = s.notna() & ~s.astype(str).str.contains(str(val), na=False)
            elif oper == "empty":
                mask = s.isna()
            elif oper == "not_empty":
                mask = s.notna()
            else:
                continue
            out = out[mask]
        elif t == "sort":
            out = out.sort_values(by=[op["column"]],
                                  ascending=not op.get("desc", False))
        elif t == "topk":
            out = (out.sort_values(by=[op["column"]],
                                   ascending=not op.get("desc", True))
                   .head(op["k"]))
        elif t == "select":
            out = out[op["columns"]]
        elif t == "rename":
            out = out.rename(columns={op["column"]: op["to"]})
        elif t == "derive":
            expr = op["expression"]
            out = out.assign(**{op["column"]:
                                lambda fr, e=expr, n=op["column"]: _eval_derive(e, fr, n)})
        elif t == "group":
            gcol = op["column"]
            agg = _build_agg(op.get("agg") or {})
            if not agg:
                out = out.groupby(gcol).size().reset_index(name="count")
            else:
                out = out.groupby(gcol).agg(agg).reset_index()
    return out.reset_index(drop=True)

def _columns_block(df, columns: Sequence[str]) -> str:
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
    all_columns: Sequence[str],
    numeric_columns: Sequence[str],
    categorical_columns: Sequence[str],
) -> str:
    ops = [
        '- {"op":"filter","column":COL,"operator":OP,"value":V}   '
        '(OP in ' + ", ".join(sorted(_TABLE_FILTER_OPS)) + '; V is one value, '
        'a list for "in"/"not_in", or a 2-element list for "between")',
        '- {"op":"filter","column":COL,"operator":"empty"|"not_empty","value":null}',
        '- {"op":"sort","column":COL,"desc":true}',
        '- {"op":"topk","column":COL,"k":10,"desc":true}   (show top-k rows)',
        '- {"op":"select","columns":[COL,...]}   (show only these columns)',
        '- {"op":"rename","column":COL,"to":NEWID}',
        '- {"op":"derive","column":NEWID,"expression":"EXPR over existing columns"}',
        '- {"op":"group","column":CATCOL,"agg":{NUMCOL:"sum"}}   '
        '(agg funcs: ' + ", ".join(sorted(_ALLOWED_AGG_FUNCS)) + ')',
    ]
    text = ("Supported operations (return a list under 'ops'):\n" +
            "\n".join(ops))
    text += (
        "\n\nnumeric columns: " + ", ".join(numeric_columns or []) +
        "\ncategorical columns: " + ", ".join(categorical_columns or [])
    )
    return text

def _build_table_prompt(
    df,
    request: str,
    all_columns: Sequence[str],
    numeric_columns: Sequence[str],
    categorical_columns: Sequence[str],
    semantics_desc: str,
    view_summary: str = "",
) -> str:
    view_block = (
        f"Current table view:\n{view_summary}\n\n" if view_summary else
        "The table currently shows the full dataset.\n\n"
    )
    return (
        "You assist a user in viewing and narrowing a table. Translate the "
        "user's request into operations that REFINE the current table view. "
        "Respond with ONLY a JSON object of the form "
        '{"ops": [ ... ]}, no prose and no code fence.\n\n'
        "Rules:\n"
        "- Use ONLY the operation types and operators listed below.\n"
        "- Use ONLY columns that exist in the CURRENT view (its column list "
        "reflects any earlier group/derive/rename).\n"
        "- These operations change what is DISPLAYED only. They never modify, "
        "delete or rewrite the underlying data, and they never execute code.\n"
        "- REFUSE destructive or mutating requests — e.g. 'delete / remove / "
        "drop a column or row permanently', 'overwrite / modify / change the "
        "data itself', 'destroy'. These cannot be expressed as display "
        "operations, so respond with {\"ops\": [], \"reason\": \"...\"} instead of "
        "approximating them (do NOT turn 'delete column X' into a 'select' of "
        "the other columns, nor 'delete rows' into a filter).\n"
        "- 'select' means show/hide columns for display only; it is not deleting "
        "them from the data.\n"
        "- An operation is applied on top of the current view: a filter narrows "
        "the rows already shown, a 'group' collapses them per category, 'topk' "
        "shows the top-k rows by a column.\n"
        "- If a request needs a value not derivable from these operations, "
        "return {\"ops\": []} with a short \"reason\" instead of inventing one.\n\n"
        f"{view_block}"
        "Dataset columns (current view):\n"
        f"{_columns_block(df, all_columns)}\n\n"
        "Column semantics:\n"
        f"{semantics_desc}\n\n"
        f"{_vocabulary_block(all_columns, numeric_columns, categorical_columns)}\n"
        f"User request: {request}\n\n"
        "Example shape:\n"
        '{"ops": [{"op":"filter","column":"year","operator":">=","value":2015}, '
        '{"op":"sort","column":"co2","desc":true}]}'
    )

def suggest_table_ops(
    llm,
    df,
    request: str,
    all_columns: Sequence[str],
    numeric_columns: Sequence[str],
    categorical_columns: Sequence[str],
    retry: bool = True,
    view_summary: str = "",
) -> TableSpec:
    if llm is None:
        return TableSpec(False, error="no LLM configured")
    if not request or not request.strip():
        return TableSpec(False, error="describe the table view you want first")

    try:
        from viztable.llm.semantics import get_semantics
        semantics_desc = get_semantics(df, llm).describe()
    except Exception:
        semantics_desc = "(unavailable)"

    prompt = _build_table_prompt(
        df, request.strip(), all_columns, numeric_columns, categorical_columns,
        semantics_desc, view_summary=view_summary,
    )

    for attempt in (1, 2):
        try:
            response = llm.invoke(prompt)
            text = response.content if hasattr(response, "content") else str(response)
        except Exception as exc:
            return TableSpec(False, error=f"LLM call failed: {exc}")

        raw = _extract_json(text)
        if raw is None:
            spec = TableSpec(False, error="could not parse a table-ops spec from the response")
        else:
            spec = validate_table_ops(
                raw, all_columns, numeric_columns, categorical_columns,
            )

        if spec.ok or not retry or attempt == 2:
            return spec

        logger.info("[tableops] spec rejected (%s); retrying", spec.error)
        prompt = (
            f"{prompt}\n\n"
            f"Your previous response was rejected: {spec.error}\n"
            "Respond again with ONLY a corrected JSON object."
        )

    return spec
