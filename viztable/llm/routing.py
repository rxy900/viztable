from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

_PURPOSES = frozenset({"table", "plot", "both", "none"})

SYSTEM = (
    "You classify a user request for a data dashboard into one purpose:\n"
    '- "table": the user wants to filter, sort, group, aggregate, select, '
    "rename or derive columns, or otherwise transform the TABLE display.\n"
    '- "plot": the user wants to create or modify a PLOT / chart / graph / '
    "figure / visualize.\n"
    '- "both": the request clearly asks for BOTH table operations and a plot\n'
    '  (e.g. "total co2 per country and plot a bar chart").\n'
    '- "none": it fits neither (a question, greeting, or destructive/refused '
    "request).\n"
    'Respond with ONLY JSON: {"purpose": "...", "reason": "..."}'
)

@dataclass
class RouteSpec:
    purpose: str
    reason: str = ""

    @property
    def table(self) -> bool:
        return self.purpose in ("table", "both")

    @property
    def plot(self) -> bool:
        return self.purpose in ("plot", "both")

def _extract_json(text: str) -> Optional[dict]:
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text or "", re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        parsed = json.loads((text or "").strip())
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{(?:[^{}]*|\{[^{}]*\})*\}",
                  (text or "").strip().replace("\n", " "), re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None

def route_request(llm, request: str) -> RouteSpec:
    if llm is None:
        return RouteSpec("both", "no LLM configured")
    if not request or not request.strip():
        return RouteSpec("none", "empty request")
    prompt = (
        f"{SYSTEM}\n\nUser request: {request.strip()}\n"
        'Purpose (exactly one of "table", "plot", "both", "none"):'
    )
    try:
        response = llm.invoke(prompt)
        text = response.content if hasattr(response, "content") else str(response)
    except Exception:
        text = ""
    raw = _extract_json(text)
    purpose = (raw or {}).get("purpose")
    if not isinstance(purpose, str) or purpose.lower() not in _PURPOSES:
        return RouteSpec("both", "could not determine purpose; offering both")
    reason = str((raw or {}).get("reason") or "")
    return RouteSpec(purpose.lower(), reason)
