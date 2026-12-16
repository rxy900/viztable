from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import polars as pl

from viztable.llm.analysis import _llm_invoke_with_retry

_METADATA_QUESTION_PHRASES = frozenset({
    "data source", "data sources", "source of this data",
    "source of the data", "sources of this data", "source for the",
    "source of the co2", "documented source", "credited for",
    "provenance", "provides the", "provided the",
    "where does this data", "where did this data",
    "where is this data", "where does the data", "where did the data",
    "come from", "came from", "originate",
    "who created", "who produced this", "who collected",
    "who compiled", "who published", "who donated", "who owns",
    "original owner", "original owners", "donor of",
    "affiliated with", "which institution", "which organisation",
    "which organization",
    "how was this data", "how was the data", "how were these data",
    "how is this dataset produced", "how was this dataset",
    "was this data collected", "was this data produced",
    "was this data received", "data received", "was collected",
    "dataset received", "this dataset received",
    "was produced", "was received",
    "methodology", "documentation", "documented",
    "past usage", "prior usage", "previously used", "prior published",
    "prior work", "published work", "reported in the",
    "citation", "how should i cite", "how do i cite", "be cited",
    "license", "licence", "terms of use",
    "data dictionary", "codebook",
    "title of this database", "title of the database",
    "according to the documentation", "the documentation say",
    "documentation state", "documentation describe",
    "documentation report", "documentation characterise",
    "documentation characterize",
})

_DATA_QUERY_VETO_PHRASES = frozenset({
    "how many", "how much", "which country", "which countries",
    "which class", "which sex", "which group", "which sector",
    "which region", "which model", "highest", "lowest", "largest",
    "smallest", "most", "least", "average", "mean of", "median",
    "total", "sum of", "count of", "percentage", "percent of",
    "correlation", "top ", "compare",
})

_DOC_OVERRIDE_PHRASES = frozenset({
    "according to the documentation", "the documentation say",
    "documentation state", "documentation describe",
    "documentation report", "documentation characterise",
    "documentation characterize", "documented past usage",
    "documented prior", "in the documentation",
    "does the documentation", "past usage",
    "was this data collected", "was this data produced",
    "was this data received", "was this dataset received",
    "who donated", "original owner",
    "per the documentation",
})

def _is_metadata_question(question: str) -> bool:
    q = question.lower()
    if any(d in q for d in _DOC_OVERRIDE_PHRASES):
        return True
    if any(v in q for v in _DATA_QUERY_VETO_PHRASES):
        return False
    return any(p in q for p in _METADATA_QUESTION_PHRASES)

def classify_question_type_llm(llm, question: str) -> bool | None:
    prompt = (
        "Classify this table-analysis question as either PROVENANCE or DATA.\n"
        "PROVENANCE: asks about the dataset's source, columns, meanings, units, "
        "licensing, citation, or metadata; the answer lives in documentation, "
        "not in the table rows.\n"
        "DATA: asks to look up, filter, aggregate, compare or analyze the table "
        "rows and needs the actual cell values.\n\n"
        f"Question: {question}\n\n"
        "Do not explain. Output exactly one word and nothing else: PROVENANCE or DATA."
    )
    try:
        resp = _llm_invoke_with_retry(llm, prompt, max_tokens=512)
        text = resp.content if hasattr(resp, "content") else str(resp)
        return _parse_class_label(text)
    except Exception:
        return None

def _parse_class_label(text) -> bool | None:
    if not text:
        return None
    cleaned = re.sub(r"[`*_#]", "", text).strip().upper()
    prov = list(re.finditer(r"\bPROVENANCE\b", cleaned))
    data = list(re.finditer(r"\bDATA\b", cleaned))
    if not prov and not data:
        return None
    last = max(prov + data, key=lambda m: m.end())
    return True if last.group() == "PROVENANCE" else False

def _resolve_metadata(question: str, classifier=None) -> bool:
    if classifier is not None:
        lab = classifier(question)
        if lab is not None:
            return lab
    return _is_metadata_question(question)

logger = logging.getLogger(__name__)

_ALLOWED_AGG_FUNCS = frozenset({
    "mean", "median", "sum", "min", "max", "std", "var",
    "count", "first", "last", "n_unique", "len",
    "null_count", "mode",
})

_ALLOWED_FILTER_OPS = frozenset({
    ">", "<", ">=", "<=", "==", "!=", "in", "not_in",
})

_MAX_LIMIT = 1000

_PLAN_MAX_TOKENS = 16384

_PLAN_ATTEMPTS = 3

_MAX_RESULT_ROWS = 100
_PREVIEW_ROWS = 100_000

_INTERPRET_OVERHEAD_TOKENS = 1024

class QueryBudgetExceededError(RuntimeError):
    pass

def _estimate_interpret_tokens(result_df, metadata_context: str) -> int:
    est_result = _estimate_context_tokens(result_df)
    est_meta = int(len(metadata_context) // _CHARS_PER_TOKEN)
    return est_result + est_meta + _INTERPRET_OVERHEAD_TOKENS

_CHARS_PER_TOKEN = 1.5

def _estimate_context_tokens(df) -> int:
    try:
        text = df.write_csv()
    except Exception:
        try:
            text = "\n".join(df.to_string().splitlines())
        except Exception:
            return 0
    return int(len(text) // _CHARS_PER_TOKEN) + 512

def _estimate_rows_tokens(df, rows: int) -> int:
    n = min(rows, df.height)
    try:
        text = df.write_csv() if n >= df.height else df.head(n).write_csv()
    except Exception:
        return _estimate_context_tokens(df)
    return int(len(text) // _CHARS_PER_TOKEN) + 512

def _table_fits_budget(df, budget_tokens, rows: int | None = None) -> bool:
    if budget_tokens is None:
        return False
    if rows is not None and rows < df.height:
        return _estimate_rows_tokens(df, rows) <= budget_tokens
    return _estimate_context_tokens(df) <= budget_tokens

@dataclass
class QueryPlan:
    select: List[str] = field(default_factory=list)
    filter: List[Tuple[str, str, Any]] = field(default_factory=list)
    group_by: List[str] = field(default_factory=list)
    agg: Dict[str, str] = field(default_factory=dict)
    sort: Optional[Tuple[str, bool]] = None
    limit: int = _MAX_LIMIT
    count_only: bool = False
    corr: List[Tuple[str, str]] = field(default_factory=list)

def validate_plan(
    raw: dict,
    columns: Sequence[str],
    schema: Optional[dict] = None,
) -> Tuple[Optional[QueryPlan], str]:
    if not isinstance(raw, dict):
        return None, "query plan must be a JSON object"

    col_set = set(columns)
    plan = QueryPlan()

    if "select" in raw:
        sel = raw["select"]
        if not isinstance(sel, list):
            return None, "'select' must be a list of column names"
        for c in sel:
            if str(c) not in col_set:
                return None, f"select: column '{c}' does not exist"
            plan.select.append(str(c))

    if "filter" in raw:
        filt = raw["filter"]
        if not isinstance(filt, dict):
            return None, "'filter' must be {column: {op: value}}"
        for col, condition in filt.items():
            if str(col) not in col_set:
                return None, f"filter: column '{col}' does not exist"
            if isinstance(condition, dict):
                if "op" in condition and "value" in condition:
                    op = str(condition["op"])
                    val = condition["value"]
                    if op not in _ALLOWED_FILTER_OPS:
                        return None, (
                            f"filter: operator '{op}' is not allowed. "
                            f"Use one of: {', '.join(sorted(_ALLOWED_FILTER_OPS))}"
                        )
                    plan.filter.append((str(col), op, val))
                else:
                    for op, val in condition.items():
                        if op not in _ALLOWED_FILTER_OPS:
                            return None, (
                                f"filter: operator '{op}' is not allowed. "
                                f"Use one of: {', '.join(sorted(_ALLOWED_FILTER_OPS))}"
                            )
                        plan.filter.append((str(col), op, val))
            else:
                plan.filter.append((str(col), "==", condition))

    if "group_by" in raw:
        gb = raw["group_by"]
        if not isinstance(gb, list):
            return None, "'group_by' must be a list of column names"
        for c in gb:
            if str(c) not in col_set:
                return None, f"group_by: column '{c}' does not exist"
            plan.group_by.append(str(c))

    if "agg" in raw:
        agg = raw["agg"]
        if not isinstance(agg, dict):
            return None, "'agg' must be {column: function}"
        gb_set = set(plan.group_by)
        for col, func in agg.items():
            if str(col) not in col_set:
                return None, (
                    f"agg: column '{col}' does not exist in the dataset. "
                    "Only use column names that appear in the schema above. "
                    "Never invent derived columns."
                )
            if str(col) in gb_set:
                return None, (
                    f"agg: column '{col}' is already in group_by. "
                    "Columns in 'agg' must be different from columns in 'group_by'. "
                    "To count rows per group, use an empty agg ({}) — "
                    "the executor adds a 'len' column automatically."
                )
            func = str(func).lower().strip()
            if func not in _ALLOWED_AGG_FUNCS:
                return None, (
                    f"agg: function '{func}' is not allowed. "
                    f"Use one of: {', '.join(sorted(_ALLOWED_AGG_FUNCS))}"
                )
            plan.agg[str(col)] = func

    if "sort" in raw:
        sort = raw["sort"]
        if isinstance(sort, dict):
            by = str(sort.get("by", ""))
            if by not in col_set:
                if by not in plan.agg:
                    return None, f"sort: column '{by}' does not exist"
            desc = bool(sort.get("desc", False))
            plan.sort = (by, desc)
        elif isinstance(sort, str):
            if sort not in col_set and sort not in plan.agg:
                return None, f"sort: column '{sort}' does not exist"
            plan.sort = (sort, True)

    if "corr" in raw:
        pairs = raw["corr"]
        if not isinstance(pairs, list):
            return None, "'corr' must be a list of [columnA, columnB] pairs"
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                return None, (
                    f"corr: each entry must be a pair of exactly two column "
                    f"names, got {pair!r}"
                )
            a, b = str(pair[0]), str(pair[1])
            for c in (a, b):
                if c not in col_set:
                    return None, f"corr: column '{c}' does not exist"
            if schema is not None:
                for c in (a, b):
                    dtype = schema.get(c)
                    is_num = getattr(dtype, "is_numeric", None)
                    if callable(is_num) and not is_num():
                        return None, (
                            f"corr: column '{c}' is not numeric "
                            f"({dtype}); correlation requires numeric columns"
                        )
            plan.corr.append((a, b))

    if "limit" in raw:
        try:
            plan.limit = min(int(raw["limit"]), _MAX_LIMIT)
        except (TypeError, ValueError):
            plan.limit = _MAX_LIMIT

    if not (plan.select or plan.filter or plan.group_by or plan.agg
            or plan.sort or plan.corr):
        return None, "empty plan — no operations specified"

    if (plan.filter and not plan.select and not plan.group_by
            and not plan.agg and not plan.sort and not plan.corr):
        plan.count_only = True

    if plan.group_by and plan.agg and plan.sort is None:
        first_agg_col = next(iter(plan.agg))
        plan.sort = (first_agg_col, True)

    return plan, ""

def _agg_expr(col: str, func: str):
    expr = pl.col(col)
    if func == "mean":
        return expr.mean().alias(col)
    if func == "median":
        return expr.median().alias(col)
    if func == "sum":
        return expr.sum().alias(col)
    if func == "min":
        return expr.min().alias(col)
    if func == "max":
        return expr.max().alias(col)
    if func == "std":
        return expr.std().alias(col)
    if func == "var":
        return expr.var().alias(col)
    if func == "count":
        return expr.count().alias(col)
    if func == "first":
        return expr.first().alias(col)
    if func == "last":
        return expr.last().alias(col)
    if func == "n_unique":
        return expr.n_unique().alias(col)
    if func == "len":
        return pl.len().alias(col)
    if func == "null_count":
        return expr.null_count().alias(col)
    if func == "mode":
        return expr.mode().first().alias(col)
    return None

def _result_columns(result) -> list:
    if isinstance(result, pl.LazyFrame):
        return result.collect_schema().names()
    return result.columns

def _lazy_collect(lf: pl.LazyFrame) -> pl.DataFrame:
    try:
        return lf.collect(engine="streaming")
    except (TypeError, ValueError):
        pass
    try:
        return lf.collect(streaming=True)
    except TypeError:
        return lf.collect()

def execute_plan(df: pl.DataFrame, plan: QueryPlan) -> pl.DataFrame:
    if not isinstance(plan, QueryPlan):
        raise TypeError("execute_plan only accepts a validated QueryPlan")

    result = df

    for col, op, val in plan.filter:
        expr = pl.col(col)
        if op == ">":
            result = result.filter(expr > val)
        elif op == "<":
            result = result.filter(expr < val)
        elif op == ">=":
            result = result.filter(expr >= val)
        elif op == "<=":
            result = result.filter(expr <= val)
        elif op == "==":
            if val is None:
                result = result.filter(expr.is_null())
            else:
                result = result.filter(expr == val)
        elif op == "!=":
            if val is None:
                result = result.filter(expr.is_not_null())
            else:
                result = result.filter(expr != val)
        elif op == "in":
            if isinstance(val, list):
                result = result.filter(expr.is_in(val))
        elif op == "not_in":
            if isinstance(val, list):
                result = result.filter(~expr.is_in(val))

    if plan.count_only:
        if isinstance(result, pl.LazyFrame):
            return _lazy_collect(result.select(pl.len().alias("count")))
        return pl.DataFrame({"count": [result.height]})

    if plan.select and not plan.group_by:
        available = [c for c in plan.select if c in _result_columns(result)]
        if available:
            result = result.select(available)

    if plan.group_by:
        agg_exprs = [_agg_expr(col, func) for col, func in plan.agg.items()]
        agg_exprs = [e for e in agg_exprs if e is not None]

        if agg_exprs:
            result = result.group_by(plan.group_by).agg(agg_exprs)
        else:
            result = result.group_by(plan.group_by).len()
    elif plan.agg:
        agg_exprs = [_agg_expr(col, func) for col, func in plan.agg.items()]
        agg_exprs = [e for e in agg_exprs if e is not None]
        if agg_exprs:
            result = result.select(agg_exprs)

    if plan.corr:
        corr_exprs = [
            pl.corr(a, b).alias(f"corr({a},{b})") for a, b in plan.corr
        ]
        result = result.select(corr_exprs)

    if plan.sort:
        by, desc = plan.sort
        if by in _result_columns(result):
            result = result.sort(by, descending=desc)

    result = result.head(plan.limit)

    if isinstance(result, pl.LazyFrame):
        result = _lazy_collect(result)
    return result

_DOUBLED_QUOTE_OP = re.compile(r'"(==|!=|>=|<=|>|<|in|not_in)""(\s*:)')

def _repair_json(text: str) -> str:
    return _DOUBLED_QUOTE_OP.sub(r'"\1"\2', text)

def _extract_json(text: str) -> Optional[dict]:
    if not text:
        return None

    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)

    text = _repair_json(text)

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

def _relevant_columns(df: pl.DataFrame, question: str, metadata_context: str,
                      max_cols: int = 20) -> list:
    q_lower = question.lower()
    always = {'country', 'year', 'iso_code', 'population', 'gdp'}
    relevant = [c for c in df.columns if c in always]

    _count_keywords = {'count', 'how many', 'number of', 'percent', 'percentage',
                       'proportion', 'ratio', 'distribution', 'balance', 'balanced',
                       'categor', 'class', 'group', 'breakdown', 'split'}
    include_all_cat = any(kw in q_lower for kw in _count_keywords)
    if include_all_cat:
        for col in df.columns:
            if col not in relevant and df.schema[col] == pl.String:
                relevant.append(col)

    for col in df.columns:
        if col in relevant:
            continue
        col_lower = col.lower().replace('_', ' ')
        col_words = col_lower.split()
        if any(w in q_lower for w in col_words if len(w) > 2):
            relevant.append(col)

    if len(relevant) < 8:
        for col in df.columns:
            if col not in relevant and df.schema[col].is_numeric():
                relevant.append(col)
            if len(relevant) >= 12:
                break

    return relevant[:max_cols]

def _sample_values(df: pl.DataFrame, col: str, n: int = 8) -> str:
    try:
        uniques = df.get_column(col).drop_nulls().unique().sort().head(n).to_list()
        return ", ".join(str(v) for v in uniques)
    except Exception:
        return ""

def _build_compute_prompt(
    df: pl.DataFrame,
    question: str,
    metadata_context: str = '',
    summary: str = '',
    n_rows: int | None = None,
) -> str:
    relevant = _relevant_columns(df, question, metadata_context)

    col_lines = []
    for col in relevant:
        dtype = str(df.schema[col])
        samples = _sample_values(df, col)
        sample_str = f"  samples: {samples}" if samples else ""
        col_lines.append(f"  - {col} ({dtype}){sample_str}")
    columns_block = "\n".join(col_lines)

    if metadata_context:
        meta_lines = []
        for line in metadata_context.split("\n"):
            if line.startswith("##") or any(f"**{c}**" in line for c in relevant):
                meta_lines.append(line)
        metadata_context = "\n".join(meta_lines[:25])

    cols = relevant
    cat_cols  = [c for c in cols if df.schema[c] == pl.String]
    num_cols  = [c for c in cols if df.schema[c].is_numeric()]
    ex_cat = cat_cols[0]  if cat_cols  else (cols[0] if cols else "col")
    ex_num = num_cols[0]  if num_cols  else (cols[-1] if cols else "val")
    ex_num2 = num_cols[1] if len(num_cols) > 1 else ex_num
    ex_cat_val = _sample_values(df, ex_cat).split(",")[0].strip() if cat_cols else "X"

    examples = (
        f'- "filter one row" → {{"filter": {{"{ex_cat}": {{"==": "{ex_cat_val}"}}}}, '
        f'"select": ["{ex_cat}", "{ex_num}"]}}\n'
        f'- "top 5 by {ex_num}" → {{"group_by": ["{ex_cat}"], '
        f'"agg": {{"{ex_num2}": "mean"}}, '
        f'"sort": {{"by": "{ex_num2}", "desc": true}}, "limit": 5}}\n'
        f'- "count per {ex_cat}" → {{"group_by": ["{ex_cat}"], "agg": {{}}}}'
        "  ← empty agg = row count\n"
    )

    return (
        "You are querying a dataset. Emit a JSON query plan — I will execute it "
        "in polars and show you the result.\n\n"
        f"Dataset: {(n_rows if n_rows is not None else df.shape[0]):,} rows. Key columns:\n{columns_block}\n\n"
        + (f"{metadata_context}\n\n" if metadata_context else "")
        + "Query plan format (respond with ONLY JSON, no explanation).\n"
        "Each filter maps a column name to an object whose KEY is the operator\n"
        "(one of ==, !=, >, <, >=, <=, in, not_in) and whose VALUE is the\n"
        "comparison value:\n"
        "```json\n"
        "{\n"
        '  "filter": {"some_column": {"==": "some_value"}},\n'
        '  "group_by": ["col1"],\n'
        '  "agg": {"col2": "func"},\n'
        '  "sort": {"by": "col", "desc": true},\n'
        '  "select": ["col1", "col2"],\n'
        '  "corr": [["colA", "colB"]],\n'
        '  "limit": 10\n'
        "}\n"
        "```\n"
        "Agg functions: mean, median, sum, min, max, std, var, count, first,\n"
        "last, n_unique, null_count, mode\n\n"
        "For a correlation between two columns use the 'corr' field, NOT agg\n"
        "(agg takes one column per function). Example:\n"
        f'  "corr": [["{ex_num}", "{ex_num2}"]]\n'
        "Both columns must be numeric. Use corr whenever a question asks how two\n"
        "measurements relate, move together, or are associated — it returns the\n"
        "exact coefficient, so never estimate one from sampled rows.\n\n"
        "RULES:\n"
        "1. Columns in 'agg' MUST NOT appear in 'group_by'. "
        "   To count rows per group use group_by with an EMPTY agg ({}) — "
        "   the executor automatically adds a 'len' (row count) column.\n"
        "2. Only use column names that exist in the dataset above. "
        "   Never invent derived columns (e.g. 'ratio', 'pct') in agg.\n"
        "3. For percentage or ratio questions, first retrieve the raw counts "
        "   (use group_by + empty agg) and compute the percentage in your "
        "   interpretation step.\n\n"
        f"Examples (using this dataset's actual columns):\n{examples}\n"
        f"Question: {question}\n"
        "JSON:"
    )

def _build_interpret_prompt(
    question: str,
    result_csv: str,
    metadata_context: str = '',
) -> str:
    return (
        "Here is the result of a data query:\n\n"
        f"```csv\n{result_csv}\n```\n\n"
        + (f"{metadata_context}\n\n" if metadata_context else "")
        + f"Original question: {question}\n\n"
        "Based on this result, provide a clear, concise answer to the question. "
        "Cite specific values from the result. Format in Markdown."
    )

def decide_routing(
    df,
    question: str,
    context_rows: int | None = None,
    context_budget: int | None = None,
    classifier=None,
    is_metadata: bool | None = None,
) -> str:
    if is_metadata is None:
        is_metadata = _resolve_metadata(question, classifier)
    if is_metadata:
        return "direct"
    if context_budget is not None:
        send_rows = (min(context_rows, df.height)
                     if context_rows is not None else df.height)
        if _table_fits_budget(df, context_budget, rows=send_rows):
            return "direct"
    return "compute"

def auto_query(
    llm,
    df: pl.DataFrame,
    question: str,
    metadata_context: str = '',
    context_rows: int | None = None,
    context_budget: int | None = None,
    classifier=None,
    direct_preview=None,
) -> str:
    is_metadata = _resolve_metadata(question, classifier)

    def _direct(max_rows: int | None = None):
        import pandas as pd
        from viztable.llm.analysis import direct_query, _MAX_ROWS_FULL
        src = df
        if isinstance(src, pl.LazyFrame):
            src = (direct_preview if direct_preview is not None
                   else src.head(_MAX_ROWS_FULL).collect())
        try:
            df_pandas = src.to_pandas()
        except Exception:
            import io as _io
            df_pandas = pd.read_csv(_io.StringIO(src.write_csv()))
        return direct_query(llm, df_pandas, question,
                            metadata_context=metadata_context, max_rows=max_rows)

    route = decide_routing(df, question, context_rows, context_budget,
                           classifier=classifier, is_metadata=is_metadata)
    if route == "direct":
        if is_metadata:
            return _direct(max_rows=context_rows)
        send_rows = (min(context_rows, df.height)
                     if context_rows is not None else df.height)
        return _direct(max_rows=send_rows)

    return compute_query(llm, df, question, metadata_context=metadata_context,
                         context_budget=context_budget)

def compute_query(
    llm,
    df: pl.DataFrame,
    question: str,
    metadata_context: str = '',
    context_budget: Optional[int] = None,
) -> str:
    if isinstance(df, pl.LazyFrame):
        scan = df
        preview = scan.head(_PREVIEW_ROWS).collect()
        n_rows = scan.select(pl.len()).collect().item()
    else:
        scan = None
        preview = df
        n_rows = None
    prompt = _build_compute_prompt(preview, question, metadata_context,
                                   n_rows=n_rows)

    plan = None
    last_text = ''
    for attempt in range(1, _PLAN_ATTEMPTS + 1):
        resp = _llm_invoke_with_retry(llm, prompt, max_tokens=_PLAN_MAX_TOKENS)
        if hasattr(resp, "content"):
            text = resp.content if resp.content is not None else ""
        else:
            text = str(resp) if resp is not None else ""
        last_text = text

        if not text.strip():
            logger.debug("Empty plan response (attempt %d/%d); retrying.",
                         attempt, _PLAN_ATTEMPTS)
            continue

        raw = _extract_json(text)
        if raw is None:
            if attempt < _PLAN_ATTEMPTS:
                prompt += (
                    "\n\nYour response could not be parsed as JSON. "
                    "Respond with ONLY a JSON object, no prose."
                )
                continue
            break

        plan, error = validate_plan(raw, list(preview.columns), schema=preview.schema)
        if plan is not None:
            break
        if attempt < _PLAN_ATTEMPTS:
            prompt += f"\n\nPlan rejected: {error}\nFix and respond with ONLY JSON."
            continue
        raise ValueError(f"Query plan rejected: {error}")

    if plan is None:
        if not last_text.strip():
            raise ValueError(
                f"LLM returned an empty plan response after {_PLAN_ATTEMPTS} attempts."
            )
        raise ValueError(
            "Could not parse a query plan from the LLM response. "
            f"Raw: {last_text[:200]}"
        )

    result = execute_plan(scan if scan is not None else df, plan)

    import io
    if context_budget is not None:
        est = _estimate_interpret_tokens(result, metadata_context)
        if est > context_budget:
            raise QueryBudgetExceededError(
                f"Query result is too large for the model context budget: "
                f"estimated {est} tokens for {result.height} rows; budget "
                f"{context_budget}. Neither direct nor compute can process this "
                "query within context — route to the external agent / code engine."
            )
        result_for_csv = result
        truncation_note = ''
    else:
        result_for_csv = result
        truncation_note = ''
        if result.height > _MAX_RESULT_ROWS:
            result_for_csv = result.head(_MAX_RESULT_ROWS)
            truncation_note = (
                f"\n\n(Result truncated to {_MAX_RESULT_ROWS} of {result.height} rows. "
                "Use the counts/aggregates shown above for any totals.)"
            )
    buf = io.BytesIO()
    result_for_csv.write_csv(buf)
    result_csv = buf.getvalue().decode("utf-8") + truncation_note

    interp_prompt = _build_interpret_prompt(question, result_csv, metadata_context)
    try:
        resp = _llm_invoke_with_retry(llm, interp_prompt)
        if hasattr(resp, "content"):
            answer = resp.content if resp.content is not None else ""
        else:
            answer = str(resp) if resp is not None else ""
    except Exception:
        answer = f"Query result:\n\n```csv\n{result_csv}\n```"

    return answer

_AGG_MAX_NUMERIC_COLS = 12
_AGG_MAX_GROUP_COLS   = 4
_AGG_MAX_GROUPS       = 15

def compute_aggregates(df: pl.DataFrame) -> str:
    if df is None or df.height == 0:
        return ""

    nrows, ncols = df.height, df.width
    parts = [
        "## Computed Aggregates",
        "",
        f"Computed by polars over all {nrows:,} rows "
        f"({ncols} columns). These values are exact, not sampled.",
        "",
        f"- Total rows: {nrows:,}",
    ]

    numeric = [c for c in df.columns if df.schema[c].is_numeric()]
    cats    = [c for c in df.columns
               if df.schema[c] in (pl.String, pl.Categorical, pl.Boolean)]

    if numeric:
        shown = numeric[:_AGG_MAX_NUMERIC_COLS]
        parts.extend(["", "### Numeric columns (all rows)", "",
                      "| column | count | mean | std | min | median | max | nulls |",
                      "|---|---|---|---|---|---|---|---|"])
        for col in shown:
            s = df.get_column(col)
            try:
                parts.append(
                    f"| {col} | {s.len() - s.null_count():,} | "
                    f"{_fmt(s.mean())} | {_fmt(s.std())} | {_fmt(s.min())} | "
                    f"{_fmt(s.median())} | {_fmt(s.max())} | {s.null_count():,} |"
                )
            except Exception:
                continue
        if len(numeric) > len(shown):
            parts.append(f"\n({len(numeric) - len(shown)} further numeric "
                         f"columns omitted for length.)")

    grouped = [c for c in cats if 1 < df.get_column(c).n_unique() <= _AGG_MAX_GROUPS]
    if grouped:
        parts.extend(["", "### Category counts (all rows)", ""])
        for col in grouped[:_AGG_MAX_GROUP_COLS]:
            try:
                counts = (df.group_by(col).len()
                            .sort("len", descending=True)
                            .head(_AGG_MAX_GROUPS))
                pairs = ", ".join(
                    f"{r[col]}: {r['len']:,} "
                    f"({r['len'] / nrows * 100:.1f}%)"
                    for r in counts.iter_rows(named=True)
                )
                parts.append(f"- **{col}** — {pairs}")
            except Exception:
                continue

    all_null = [c for c in df.columns if df.get_column(c).null_count() == nrows]
    if all_null:
        parts.append("")
        parts.append(f"- Columns with no data at all: {', '.join(all_null)}")

    return "\n".join(parts)

def _fmt(v) -> str:
    if v is None:
        return "n/a"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f != f:
        return "n/a"
    if f == int(f) and abs(f) < 1e15:
        return f"{int(f):,}"
    return f"{f:,.4g}"
