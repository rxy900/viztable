from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

_VALID_ROLES = {"dimension", "metric"}
_VALID_BETTER = {"lower", "higher", "neutral"}

_DIMENSION_CARDINALITY = 12

class ColumnSemantics:

    __slots__ = ("_roles", "_better", "_llm_used")

    def __init__(
        self,
        roles: Dict[str, str],
        better: Dict[str, str],
        llm_used: bool = False,
    ):
        self._roles = roles
        self._better = better
        self._llm_used = llm_used

    def role(self, column: str) -> str:
        return self._roles.get(column, "dimension")

    def better(self, column: str) -> str:
        return self._better.get(column, "neutral")

    def metrics(self) -> List[str]:
        return [c for c, r in self._roles.items() if r == "metric"]

    def dimensions(self) -> List[str]:
        return [c for c, r in self._roles.items() if r == "dimension"]

    @property
    def llm_used(self) -> bool:
        return self._llm_used

    def describe(self) -> str:
        lines = []
        for col, role in self._roles.items():
            if role == "metric":
                direction = self._better.get(col, "neutral")
                suffix = {
                    "lower": " (lower is better)",
                    "higher": " (higher is better)",
                    "neutral": "",
                }[direction]
                lines.append(f"  - {col}: metric{suffix}")
            else:
                lines.append(f"  - {col}: dimension")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "roles": dict(self._roles),
            "better": dict(self._better),
            "llm_used": self._llm_used,
        }

    def __repr__(self) -> str:
        src = "llm" if self._llm_used else "heuristic"
        return (
            f"ColumnSemantics(source={src}, "
            f"metrics={len(self.metrics())}, dimensions={len(self.dimensions())})"
        )

_DIMENSION_NAME_HINTS = ("time", "date", "hour", "lead", "step", "index",
                         "_id", "id_", "key", "year", "month", "day", "cycle",
                         "epoch", "iter", "level", "height", "depth")

_LOWER_IS_BETTER = ("rmse", "mae", "mse", "error", "err", "loss", "cost")
_HIGHER_IS_BETTER = ("acc", "accuracy", "score", "skill", "fss", "r2", "auc",
                     "precision", "recall", "f1", "correlation", "corr")
_NEUTRAL_METRIC = ("bias", "mean", "median", "std", "var", "count", "n_",
                   "total", "sum")

def _heuristic_semantics(df: pd.DataFrame) -> ColumnSemantics:
    roles: Dict[str, str] = {}
    better: Dict[str, str] = {}

    for col in df.columns:
        lowered = str(col).lower()
        is_numeric = pd.api.types.is_numeric_dtype(df[col])

        if not is_numeric:
            roles[col] = "dimension"
            better[col] = "neutral"
            continue

        if any(k in lowered for k in _DIMENSION_NAME_HINTS):
            roles[col] = "dimension"
            better[col] = "neutral"
            continue

        direction = None
        if any(k in lowered for k in _NEUTRAL_METRIC):
            direction = "neutral"
        elif any(k in lowered for k in _LOWER_IS_BETTER):
            direction = "lower"
        elif any(k in lowered for k in _HIGHER_IS_BETTER):
            direction = "higher"

        if direction is not None:
            roles[col] = "metric"
            better[col] = direction
            continue

        try:
            nunique = df[col].nunique(dropna=True)
        except Exception:
            nunique = None

        if nunique is not None and nunique <= _DIMENSION_CARDINALITY:
            roles[col] = "dimension"
            better[col] = "neutral"
            continue

        roles[col] = "metric"
        better[col] = "neutral"

    return ColumnSemantics(roles, better, llm_used=False)

def _build_prompt(df: pd.DataFrame) -> str:
    lines = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        try:
            nunique = int(df[col].nunique(dropna=True))
            samples = df[col].dropna().unique()[:4]
            sample_str = ", ".join(str(s) for s in samples)
        except Exception:
            nunique, sample_str = -1, ""
        lines.append(
            f"  - {col} (dtype={dtype}, {nunique} unique): e.g. {sample_str}"
        )

    columns_block = "\n".join(lines)
    col_names = ", ".join(f'"{c}"' for c in df.columns)

    return (
        "Classify each column of a dataset.\n\n"
        "Columns:\n"
        f"{columns_block}\n\n"
        "For each column decide:\n"
        '  - "role": "metric" if it is a measured/computed quantity that one '
        'would aggregate or compare; "dimension" if it identifies, groups or '
        "indexes records (including numeric axes like lead time or year).\n"
        '  - "better": for metrics only — "lower" if smaller values indicate '
        'better performance (e.g. an error), "higher" if larger values are '
        'better (e.g. a skill score), "neutral" otherwise (e.g. a signed bias, '
        "or a descriptive quantity with no good direction).\n"
        '    Use "neutral" for every dimension.\n\n'
        "Respond with ONLY a JSON object, no prose and no code fence, mapping "
        f"each of these column names ({col_names}) to an object with keys "
        '"role" and "better".\n\n'
        "Example shape:\n"
        '{"temperature": {"role": "metric", "better": "neutral"}, '
        '"station": {"role": "dimension", "better": "neutral"}}'
    )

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

def _coerce(
    raw: dict,
    df: pd.DataFrame,
    fallback: ColumnSemantics,
) -> ColumnSemantics:
    roles: Dict[str, str] = {}
    better: Dict[str, str] = {}

    for col in df.columns:
        entry = raw.get(col)
        if not isinstance(entry, dict):
            roles[col] = fallback.role(col)
            better[col] = fallback.better(col)
            continue

        role = str(entry.get("role", "")).strip().lower()
        direction = str(entry.get("better", "")).strip().lower()

        roles[col] = role if role in _VALID_ROLES else fallback.role(col)

        if roles[col] == "metric":
            better[col] = (
                direction if direction in _VALID_BETTER else fallback.better(col)
            )
        else:
            better[col] = "neutral"

    return ColumnSemantics(roles, better, llm_used=True)

def infer_semantics(df: pd.DataFrame, llm=None) -> ColumnSemantics:
    fallback = _heuristic_semantics(df)

    if llm is None:
        return fallback

    try:
        response = llm.invoke(_build_prompt(df))
        text = response.content if hasattr(response, "content") else str(response)
    except Exception as exc:
        logger.warning("[semantics] LLM call failed (%s); using heuristics", exc)
        return fallback

    raw = _extract_json(text)
    if raw is None:
        logger.warning("[semantics] could not parse LLM response; using heuristics")
        return fallback

    return _coerce(raw, df, fallback)

_cache: Dict[tuple, ColumnSemantics] = {}

def _cache_key(df: pd.DataFrame) -> tuple:
    return (id(df), df.shape, tuple(df.columns))

def get_semantics(df: pd.DataFrame, llm=None, refresh: bool = False) -> ColumnSemantics:
    key = _cache_key(df)

    if not refresh:
        hit = _cache.get(key)
        if hit is not None:
            if hit.llm_used or llm is None:
                return hit

    result = infer_semantics(df, llm)
    _cache[key] = result
    return result

def clear_cache() -> None:
    _cache.clear()
