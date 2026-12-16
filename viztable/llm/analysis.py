from __future__ import annotations

import logging
import time
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)

_LLM_MAX_RETRIES  = 3
_LLM_BACKOFF_S    = [5, 15, 30]
_TRANSIENT_ERRORS = ("timed out", "timeout", "connection", "refused",
                     "reset", "broken pipe", "eof", "remote end")

def _llm_invoke_with_retry(llm, prompt: str, max_tokens: int | None = None):
    for attempt in range(_LLM_MAX_RETRIES):
        try:
            return llm.invoke(prompt, max_tokens=max_tokens)
        except TypeError:
            return llm.invoke(prompt)
        except Exception as exc:
            msg = str(exc).lower()
            transient = any(k in msg for k in _TRANSIENT_ERRORS)
            if transient and attempt < _LLM_MAX_RETRIES - 1:
                wait = _LLM_BACKOFF_S[attempt]
                logger.debug(
                    "LLM transient error (attempt %d/%d), retrying in %ds: %s",
                    attempt + 1, _LLM_MAX_RETRIES, wait, exc,
                )
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("LLM call failed: max retries exceeded")

_MAX_ROWS_FULL = 200
_SAMPLE_ROWS = 50

_MAX_HISTORY_TURNS = 6

def _build_data_context(df: pd.DataFrame, max_rows: int | None = None) -> str:
    parts = []

    nrows, ncols = df.shape
    parts.append(f"## Dataset Overview\n- Rows: {nrows}\n- Columns: {ncols}")

    col_info = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        nunique = df[col].nunique()
        nulls = df[col].isna().sum()
        col_info.append(f"  - `{col}` ({dtype}): {nunique} unique, {nulls} nulls")
    parts.append("## Columns\n" + "\n".join(col_info))

    numeric_df = df.select_dtypes(include="number")
    if not numeric_df.empty:
        stats = numeric_df.describe().to_string()
        parts.append(f"## Numeric Statistics\n```\n{stats}\n```")

    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    cat_parts = []
    for col in cat_cols:
        if df[col].nunique() <= 20:
            vc = df[col].value_counts().head(10)
            vc_str = ", ".join(f"{k}({v})" for k, v in vc.items())
            cat_parts.append(f"  - `{col}`: {vc_str}")
    if cat_parts:
        parts.append("## Categorical Columns (value counts)\n" + "\n".join(cat_parts))

    full_limit = max_rows if max_rows is not None else _MAX_ROWS_FULL
    if nrows <= full_limit:
        csv_str = df.to_csv(index=False)
        parts.append(f"## Full Data (CSV)\n```csv\n{csv_str}```")
    elif max_rows is not None:
        slab = df.head(max_rows).to_csv(index=False)
        parts.append(
            f"## Data Slab (first {max_rows} of {nrows} rows)\n```csv\n{slab}```"
        )
    else:
        head = df.head(_SAMPLE_ROWS).to_csv(index=False)
        tail = df.tail(_SAMPLE_ROWS).to_csv(index=False, header=False)
        parts.append(
            f"## Data Sample (first {_SAMPLE_ROWS} + last {_SAMPLE_ROWS} of {nrows} rows)\n"
            f"```csv\n{head}\n...\n{tail}```"
        )

    return "\n\n".join(parts)

def direct_query(
    llm,
    df: pd.DataFrame,
    question: str,
    system_prompt: str | None = None,
    history: list | None = None,
    metadata_context: str = '',
    max_rows: int | None = None,
) -> str:
    data_context = _build_data_context(df, max_rows=max_rows)

    parts = [
        "You have access to the following dataset:\n",
    ]

    if metadata_context:
        parts.append(f"{metadata_context}\n\n")

    parts.extend([
        f"{data_context}\n",
        "---\n",
    ])

    if history:
        turns = [
            f"{'User' if m.get('role') == 'user' else 'Assistant'}: "
            f"{m.get('content', '')}"
            for m in history[-_MAX_HISTORY_TURNS:]
        ]
        parts.append(
            "Earlier in this conversation:\n" + "\n\n".join(turns) + "\n\n---\n"
        )

    parts.append(
        f"**Question:** {question}\n\n"
        "Answer the question based strictly on the data above. "
        "Be precise and cite specific values from the data when possible."
    )

    response = _llm_invoke_with_retry(llm, "\n".join(parts))
    if hasattr(response, "content"):
        content = response.content if response.content is not None else ""
    else:
        content = str(response) if response is not None else ""
    return content

def direct_analyze(
    llm,
    df: pd.DataFrame,
    system_prompt: str | None = None,
    metadata_context: str = '',
    aggregates_context: str = '',
) -> str:
    data_context = _build_data_context(df)

    parts = ["You have access to the following dataset:\n\n"]

    if metadata_context:
        parts.append(f"{metadata_context}\n\n")

    parts.extend([
        f"{data_context}\n\n",
    ])

    if aggregates_context:
        parts.append(
            f"{aggregates_context}\n\n"
            "The aggregate values above were computed over the complete table "
            "and are exact. The data rows shown earlier are only a sample. "
            "When you state a total, mean, count or proportion, take it from "
            "the computed aggregates and never from the sampled rows.\n\n"
        )

    parts.extend([
        "---\n\n",
        "Provide a comprehensive analysis of this dataset. Include:\n"
        "1. **Summary** — what is this data about, key dimensions\n"
        "2. **Key findings** — notable patterns, trends, outliers\n"
        "3. **Statistical highlights** — important metrics, comparisons\n"
        "4. **Recommendations** — what to investigate further\n\n"
        "Format your response in Markdown.\n",
    ])

    response = _llm_invoke_with_retry(llm, "".join(parts))
    if hasattr(response, "content"):
        content = response.content if response.content is not None else ""
    else:
        content = str(response) if response is not None else ""
    return content

def dfagent_analyze(llm, df: pd.DataFrame) -> tuple[str, str]:
    try:
        from dfagent import DFAgent
    except Exception as exc:
        raise ImportError(
            f"dfagent could not be loaded ({type(exc).__name__}: {exc}). "
            "Use the direct LLM analysis path instead."
        ) from exc

    agent = DFAgent(llm=llm)
    report, thinking = agent.analyze_with_thinking(df)
    return report, thinking

def dfagent_query(llm, df: pd.DataFrame, question: str) -> tuple[str, str]:
    try:
        from dfagent import DFAgent
    except Exception as exc:
        raise ImportError(
            f"dfagent could not be loaded ({type(exc).__name__}: {exc}). "
            "Use the direct LLM analysis path instead."
        ) from exc

    agent = DFAgent(llm=llm)
    answer, thinking = agent.query_with_thinking(df, question)
    return answer, thinking
