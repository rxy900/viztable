#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json

def group_for(qtype):
    return {
        "FactChecking": "f_bt",
        "NumericalReasoning": "c_bt",
        "DataAnalysis": "p_bt",
    }.get(qtype)

def load_tablebench(path, limit=0):
    out = []
    n = 0
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            g = group_for(r.get("qtype"))
            if g is None:
                continue
            out.append({
                "id": str(r["id"]),
                "group": g,
                "q": r["question"],
                "truth": str(r.get("answer", "")).strip(),
                "qtype": r.get("qtype"),
                "qsubtype": r.get("qsubtype"),
                "table": r.get("table"),
            })
            n += 1
            if limit and n >= limit:
                break
    return out

def to_viztable_groups(questions):
    from collections import defaultdict
    by_g = defaultdict(list)
    for rec in questions:
        by_g[rec["group"]].append(rec)
    groups = {}
    for g, items in by_g.items():
        groups[g] = {"name": f"TableBench {g}", "description": f"TableBench TQA {g}",
                     "questions": [
                         {"id": f"{g[-1].upper()}{i}", "q": it["q"],
                          "truth": it["truth"], "table": it["table"],
                          "qtype": it["qtype"], "qsubtype": it["qsubtype"]}
                         for i, it in enumerate(items, 1)]}
    return groups

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="inputs/TableBench/TableBench.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="benchmark_question_groups_tablebench.json")
    args = ap.parse_args()

    qs = load_tablebench(args.input, args.limit)
    groups = to_viztable_groups(qs)
    with open(args.out, "w") as f:
        json.dump(groups, f, indent=2, default=str)
    print(f"Loaded {len(qs)} TableBench questions -> groups {list(groups)}")
    for g, gd in groups.items():
        print(f"  {g}: {len(gd['questions'])}")

if __name__ == "__main__":
    main()
