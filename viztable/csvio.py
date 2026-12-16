from __future__ import annotations

import csv
import logging
import re
from pathlib import Path
from typing import Any

import polars as pl

logger = logging.getLogger(__name__)

_CANDIDATE_SEPARATORS = (",", ";", "\t", "|")

_SNIFF_BYTES = 64 * 1024
_INFER_SCHEMA_LENGTH = 10000

_NUMBER_WITH_UNIT = re.compile(
    r"""^\s*
    (?P<number>[-+]?(?:\d{1,3}(?:,\d{3})+|\d*)(?:\.\d+)?(?:[eE][-+]?\d+)?)
    \s*
    (?P<unit>[A-Za-z%/µ°]+[A-Za-z0-9%/^*\-·]*)
    \s*$
    """,
    re.VERBOSE,
)

_UNIT_MATCH_THRESHOLD = 0.95

def _read_sample(path: Path, n_bytes: int = _SNIFF_BYTES) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read(n_bytes)

def sniff_separator(path: str | Path) -> str:
    path = Path(path)
    try:
        sample = _read_sample(path)
    except OSError as exc:
        logger.warning("[csvio] could not read %s for sniffing: %s", path, exc)
        return ","

    if not sample.strip():
        return ","

    header = sample.splitlines()[0] if sample.splitlines() else ""

    counts: dict[str, int] = {}
    for sep in _CANDIDATE_SEPARATORS:
        try:
            fields = next(csv.reader([header], delimiter=sep))
        except (csv.Error, StopIteration):
            continue
        counts[sep] = len(fields)

    sniffed = None
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="".join(_CANDIDATE_SEPARATORS))
        sniffed = dialect.delimiter
    except csv.Error:
        pass

    best_count = max(counts.values()) if counts else 1

    if sniffed and counts.get(sniffed, 0) > 1:
        return sniffed

    if best_count > 1:
        for sep in _CANDIDATE_SEPARATORS:
            if counts.get(sep) == best_count:
                return sep

    return ","

def _is_unnamed(name: str) -> bool:
    stripped = str(name).strip()
    if stripped == "":
        return True
    return bool(re.fullmatch(r"Unnamed:\s*\d+", stripped))

def _looks_like_row_index(series: pl.Series, n_rows: int) -> bool:
    if series.dtype not in (pl.Int8, pl.Int16, pl.Int32, pl.Int64,
                            pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64):
        return False
    if series.null_count() or series.n_unique() != n_rows:
        return False
    try:
        first, last = series[0], series[-1]
    except IndexError:
        return False
    return (first, last) in ((0, n_rows - 1), (1, n_rows))

def _parse_number_with_unit(value: str) -> float | None:
    m = _NUMBER_WITH_UNIT.match(value)
    if not m:
        return None
    number = m.group("number").replace(",", "")
    if number in ("", "+", "-", "."):
        return None
    try:
        return float(number)
    except ValueError:
        return None

def _derive_numeric_columns(df: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, str]]:
    derived: dict[str, str] = {}

    for name in df.columns:
        if df.schema[name] != pl.String:
            continue

        series = df.get_column(name)
        non_null = series.drop_nulls()
        if len(non_null) == 0:
            continue

        parsed = [_parse_number_with_unit(v) for v in non_null.to_list()]
        matched = sum(p is not None for p in parsed)
        if matched / len(non_null) < _UNIT_MATCH_THRESHOLD:
            continue

        new_name = f"{name}_value"
        suffix = 2
        while new_name in df.columns or new_name in derived.values():
            new_name = f"{name}_value{suffix}"
            suffix += 1

        values = [_parse_number_with_unit(v) if v is not None else None
                  for v in series.to_list()]
        df = df.with_columns(pl.Series(new_name, values, dtype=pl.Float64))
        derived[name] = new_name
        logger.info("[csvio] derived numeric column %r from %r", new_name, name)

    return df, derived

def read_csv_smart(
    path: str | Path,
    separator: str | None = None,
    drop_index_column: bool = True,
    derive_numeric: bool = True,
    return_info: bool = False,
) -> pl.DataFrame | tuple[pl.DataFrame, dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    sep = separator or sniff_separator(path)

    info: dict[str, Any] = {
        "path": str(path),
        "separator": sep,
        "separator_was_sniffed": separator is None,
        "dropped_columns": [],
        "derived_columns": {},
    }

    try:
        df = pl.read_csv(
            path,
            separator=sep,
            infer_schema_length=_INFER_SCHEMA_LENGTH,
            try_parse_dates=True,
        )
    except Exception as exc:
        if separator is None and sep != ",":
            logger.warning(
                "[csvio] read with separator %r failed (%s); retrying with ','",
                sep, exc,
            )
            df = pl.read_csv(path, infer_schema_length=_INFER_SCHEMA_LENGTH)
            info["separator"] = ","
        else:
            raise

    if drop_index_column and df.width > 1:
        first = df.columns[0]
        if _is_unnamed(first) and _looks_like_row_index(
            df.get_column(first), df.height
        ):
            df = df.drop(first)
            info["dropped_columns"].append(first)
            logger.info("[csvio] dropped unnamed index column %r", first)

    renames = {}
    for i, name in enumerate(df.columns):
        if _is_unnamed(name):
            candidate = f"column_{i}"
            while candidate in df.columns or candidate in renames.values():
                candidate = f"{candidate}_"
            renames[name] = candidate
    if renames:
        df = df.rename(renames)
        info["renamed_columns"] = renames
        logger.info("[csvio] renamed unnamed columns: %s", renames)

    if derive_numeric:
        df, derived = _derive_numeric_columns(df)
        info["derived_columns"] = derived

    info["shape"] = df.shape
    info["columns"] = list(df.columns)

    return (df, info) if return_info else df

def describe_load(info: dict[str, Any]) -> str:
    rows, cols = info.get("shape", (0, 0))
    parts = [f"{rows} rows x {cols} cols"]

    sep = info.get("separator", ",")
    if sep != ",":
        shown = {"\t": "tab", ";": "semicolon", "|": "pipe"}.get(sep, repr(sep))
        parts.append(f"{shown}-separated")

    if info.get("dropped_columns"):
        parts.append("dropped index column")
    if info.get("derived_columns"):
        names = ", ".join(info["derived_columns"].values())
        parts.append(f"added numeric {names}")

    return " · ".join(parts)
