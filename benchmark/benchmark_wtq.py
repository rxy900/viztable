#!/usr/bin/env python3
from __future__ import annotations
import argparse
import csv
import json
import re
from pathlib import Path

def group_for(question: str) -> str:
    q = (question or "").lower()
    if any(k in q for k in ("how many", "total", "sum ", "average", "what is the difference",
                            "how much", "percent", "calculate", "median", "when did", "last year",
                            "first year", "which year")):
        return "c_w"
    if any(k in q for k in ("which", "who", "what", "where", "when", "name the", "country",
                            "city", "team", "company", "player", "find", "list")):
        return "f_w"
    return "p_w"

def load_wtq(wtq_dir: Path, split: str = "random-split-1-dev", limit: int = 0):
    tsv = Path(wtq_dir) / f"{split}.tsv"
    questions = []
    n = 0
    with open(tsv, newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if len(row) < 4 or row[0] == "id":
                continue
            qid, utterance, context, target = row[0], row[1], row[2], row[3]
            questions.append({
                "id": qid,
                "group": group_for(utterance),
                "q": utterance,
                "truth": target.strip(),
                "table": context,
            })
            n += 1
            if limit and n >= limit:
                break
    return questions

def to_viztable_groups(questions):
    from collections import defaultdict
    by_g = defaultdict(list)
    for rec in questions:
        by_g[rec["group"]].append(rec)
    groups = {}
    for g, items in by_g.items():
        entries = []
        for i, it in enumerate(items, 1):
            entries.append({
                "id": f"{g[-1].upper()}{i}",
                "q": it["q"],
                "truth": it["truth"],
                "table": it["table"],
            })
        groups[g] = {"name": f"WTQ {g}", "description": f"WikiTableQuestions {g}",
                     "questions": entries}
    return groups

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="inputs/wtq")
    ap.add_argument("--split", default="random-split-1-dev")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--out", default="benchmark_question_groups_wtq.json")
    args = ap.parse_args()

    qs = load_wtq(Path(args.input), args.split, args.limit)
    groups = to_viztable_groups(qs)
    with open(args.out, "w") as f:
        json.dump(groups, f, indent=2, default=str)
    print(f"Loaded {len(qs)} questions from {args.split} -> groups {list(groups)} in {args.out}")
    for g, gd in groups.items():
        print(f"  {g}: {len(gd['questions'])} questions")

if __name__ == "__main__":
    main()
