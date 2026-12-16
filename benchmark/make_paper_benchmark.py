#!/usr/bin/env python3
from __future__ import annotations
import argparse
import glob
import json
import os
import statistics

ENGINES = ["compute", "direct", "auto", "pandasai"]
_PHRASES = ("no information available", "not possible", "could not determine",
            "cannot determine", "does not contain", "no data available",
            "unable to determine", "empty plan response")

def _substantive(x: dict) -> bool:
    if x.get("error"):
        return False
    a = str(x.get("answer", "")).lower()
    if not a.strip():
        return False
    return not any(p in a for p in _PHRASES)

JUDGE_LABEL = os.environ.get("JUDGE_LABEL", "default")

CONFIGS = [
    {
        "label": "gemma4_262144",
        "display": "256K — gemma4-26B (262,144)",
        "window": 262144,
        "science": "paper_benchmark/gemma4_262144/science",
        "ph1": "paper_benchmark/gemma4_262144/external",
        "judge_mode": "baseline_summary",
        "judge_label": JUDGE_LABEL,
    },
    {
        "label": "qwen3.8_1048576",
        "display": "1M — qwen3.8-27B (1,048,576)",
        "window": 1048576,
        "science": "paper_benchmark/qwen3.8_1048576/science",
        "ph1": "paper_benchmark/qwen3.8_1048576/external",
        "judge_mode": "baseline_summary",
        "judge_label": JUDGE_LABEL,
    },
    {
        "label": "qwen3.8_262144",
        "display": "256K (qwen) — qwen3.8-27B (262,144)",
        "window": 262144,
        "science": "paper_benchmark/qwen3.8_262144/science",
        "ph1": "paper_benchmark/qwen3.8_262144/external",
        "judge_mode": "baseline_summary",
        "judge_label": JUDGE_LABEL,
    },
]
DATASETS = ["co2", "abalone", "wine"]

def _science_dir(ds: str, cfg) -> str | None:
    d = os.path.join(cfg["science"], ds)
    if os.path.isdir(d):
        return d
    return None

def _baseline_engines(ctx_dir: str, ds: str) -> dict:
    js = glob.glob(os.path.join(ctx_dir, f"benchmark_{ds}_context_cases.json"))
    if not js:
        return {}
    data = json.load(open(js[0]))
    case = data.get("cases", {}).get("baseline", {})
    return case.get("engines", {})

def _substantive_counts(engines: dict) -> dict:
    return {e: sum(1 for x in vs if _substantive(x)) for e, vs in engines.items()}

def _latency(engines: dict) -> dict:
    out = {}
    for e, vs in engines.items():
        t = [x.get("time_s") for x in vs if x.get("time_s") is not None]
        if len(t) > 1:
            t = t[1:]
        if t:
            out[e] = (round(statistics.mean(t), 1), round(statistics.median(t), 1))
    return out

def _judge_table(cfg, ctx_dir: str, ds: str) -> dict | None:
    if not ctx_dir:
        return None
    if cfg["judge_mode"] == "summary_file":
        p = os.path.join(ctx_dir, "accuracy", "summary.json")
        if not os.path.exists(p):
            return None
        return json.load(open(p))
    label = cfg.get("judge_label", "default")
    p = os.path.join(ctx_dir, "accuracy2", label, "summary.json")
    if not os.path.exists(p):
        return None
    s = json.load(open(p))
    return s.get("baseline", None)

def _phase2_md(cfg) -> str:
    lines = []
    cover = {}
    judge = {}
    lat = {}
    any_ctx = False
    for ds in DATASETS:
        ctx = _science_dir(ds, cfg)
        if not ctx:
            continue
        any_ctx = True
        eng = _baseline_engines(ctx, ds)
        cover[ds] = _substantive_counts(eng)
        judge[ds] = _judge_table(cfg, ctx, ds)
        lat[ds] = _latency(eng)
    if not any_ctx:
        return "  _No Phase-2 results found for this window._\n"
    lines.append("**Coverage (substantive responses / 50, baseline case):**")
    lines.append("")
    hdr = "| dataset | " + " | ".join(ENGINES[:4]) + " |"
    lines.append(hdr)
    lines.append("|" + "---|" * (1 + len(ENGINES[:4])))
    for ds in DATASETS:
        row = [ds]
        for e in ENGINES[:4]:
            v = cover.get(ds, {}).get(e)
            row.append(f"{v if v is not None else '—'}")
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    lines.append("")
    lines.append("**Judge correctness (correct / 50, baseline case):**")
    lines.append("")
    lines.append("| dataset | " + " | ".join(ENGINES) + " |")
    lines.append("|" + "---|" * (1 + len(ENGINES)))
    has_judge = False
    for ds in DATASETS:
        j = judge.get(ds)
        if not j:
            continue
        has_judge = True
        row = [ds]
        for e in ENGINES:
            row.append(j.get(e, "—"))
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    if not has_judge:
        lines.append("| _pending_ | " + " | ".join(["—"] * len(ENGINES)) + " |")
    lines.append("")
    lines.append("**Latency (mean / median s, first query dropped):**")
    lines.append("")
    lines.append("| dataset | engine | mean | median |")
    lines.append("|---|---|--:|--:|")
    for ds in DATASETS:
        for e in ENGINES[:4]:
            v = lat.get(ds, {}).get(e)
            if not v:
                continue
            lines.append(f"| {ds} | {e} | {v[0]} | {v[1]} |")
    lines.append("")
    return "\n".join(lines)

def _phase1(cfg) -> str:
    ph1 = cfg["ph1"]
    if not os.path.isdir(ph1):
        return "  _No Phase-1 results found._\n"
    lines = []
    cells = [("core", "core"), ("metadata", "metadata"),
             ("llm_routing", "llm_routing"),
             ("pandasai", "pandasai")]
    for suite in ["wtq", "tablebench"]:
        lines.append(f"**{suite.upper()} (value-match, correct-total);** judge "
                     "accuracy for Phase-1 cells is not yet graded under the "
                     "unified glm5.3 judge protocol (pending); value is the "
                     "reported metric because prose answers are penalised by a "
                     "single-value match.")
        lines.append("")
        lines.append("| engine | core | metadata | llm_routing | pandasai |")
        lines.append("|---|---|---|---|---|")
        all_eng = set()
        cellvals = {}
        suite_dir = os.path.join(ph1, suite)
        for _, cell in cells:
            p = os.path.join(suite_dir, f"{suite}__{cell}.json")
            if not os.path.exists(p):
                cellvals[cell] = {}
                continue
            pooled = json.load(open(p)).get("pooled", {})
            d = {}
            for k, v in pooled.items():
                if k.endswith("_j"):
                    d[k[:-2]] = (d.get(k[:-2]) or {}) | {"_j": v}
                else:
                    d.setdefault(k, {})
                    d[k]["_v"] = v
            cellvals[cell] = d
            all_eng |= set(d.keys())
        order = ["direct", "compute", "auto", "pandasai"]
        for e in ([x for x in order if x in all_eng] + sorted(all_eng - set(order))):
            row = [e]
            for _, cell in cells:
                d = cellvals.get(cell, {})
                v = d.get(e, {})
                if not v:
                    row.append("—")
                else:
                    vv = v.get("_v")
                    jj = v.get("_j")
                    row.append(f"{vv[0]}/{vv[1]}" if vv else "—")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines)

def render() -> str:
    L = ["# Paper benchmark evaluation (auto-generated)",
         "",
         "> Regenerated from the `paper_benchmark/` store by",
         "> `python3 make_paper_benchmark.py`; the store is assembled from the raw",
         "> per-query answers (`benchmark_results/` for the agents, `paper_experiments/`",
          "> for direct/compute/auto) by `build_paper_benchmark.py`. Results are keyed",
          "> by engine / dataset / model / context-window so each served model+window",
          "> is reported separately and never conflated.",
           f"> Phase-2 judge correctness is the `{JUDGE_LABEL}` catalog under "
           "> `accuracy2/<label>/` (engine-blind, content-deduplicated; this "
           "> revision: GLM-5.3 via `grade_glm53_judge.py`); each judge writes "
           "> its own `accuracy2/<label>/` so different judges' scores never mix."]
    for cfg in CONFIGS:
        L.append("")
        L.append(f"## {cfg['display']}")
        L.append("")
        L.append("### Phase 2 — scientific tables (co2 / abalone / wine)")
        L.append("")
        L.append(_phase2_md(cfg).rstrip())
        L.append("")
        L.append("### Phase 1 — out-of-domain QA (WTQ, TableBench)")
        L.append("")
        L.append(_phase1(cfg).rstrip())
    L.append("")
    return "\n".join(L)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper_benchmark_evaluation.md")
    a = ap.parse_args()
    txt = render()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write(txt)
    print(f"wrote {a.out} ({len(txt)} chars)")
