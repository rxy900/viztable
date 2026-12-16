#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import random
import re

import sys as _sys, os as _osp; _sys.path.insert(0, _osp.path.dirname(_osp.path.dirname(_osp.path.abspath(__file__))))  # repo root (script moved under benchmark/)
from viztable.llm.locallm_provider import LocalLLM

API_BASE = "http://localhost:12434"
SYSTEM = (
    "You are grading whether an ANSWER to a QUESTION is factually correct, given "
    "a GROUND TRUTH. The answer must contain the correct value(s) or facts. A "
    "partially correct answer or one with a wrong number is INCORRECT. If the "
    "question cannot be answered from the given data, CORRECT means the answer "
    "says so appropriately. Reply with exactly one line: CORRECT or INCORRECT, "
    "and nothing else."
)

def prompt(q, truth, answer):
    return ("QUESTION: " + q + "\nGROUND TRUTH: " + truth +
            "\nANSWER: " + answer + "\nVerdict:")

def parse(text):
    m = re.search(r'\b(CORRECT|INCORRECT)\b', str(text or "").upper())
    return m.group(1) if m else "UNCLEAR"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--judge", default="nci-model")
    ap.add_argument("--subset", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--source", default=None,
                    help="Explicit benchmark *_context_cases.json if not derivable")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.verdicts)]
    rng = random.Random(args.seed)
    chosen = rng.sample(rows, min(args.subset, len(rows)))

    src = None
    if args.source:
        src = json.load(open(args.source))
    else:
        import glob
        import os
        cand = os.path.join(os.path.dirname(os.path.dirname(args.verdicts)),
                            "benchmark_*_context_cases.json")
        hits = glob.glob(cand)
        if len(hits) == 1:
            src = json.load(open(hits[0]))
    if src is None:
        print("Could not resolve the source benchmark JSON; pass --source explicitly.")
        return

    llm = LocalLLM(api_base=API_BASE, model=args.judge, temperature=0.0,
                  max_tokens=2048, timeout=180)
    agree = disagree = unclear = 0
    for v in chosen:
        case = v["case"]
        engine = v["engine"]
        if case not in src["cases"] or engine not in src["cases"][case]["engines"]:
            continue
        items = {x["id"]: x for x in src["cases"][case]["engines"][engine]}
        it = items.get(v["id"])
        if it is None:
            continue
        try:
            j = parse(llm.invoke(prompt(
                it["question"], str(it["ground_truth"]), str(it["answer"]))))
        except Exception as e:
            print("!!", v["key"], e, flush=True)
            continue
        ok = j == v["verdict"]
        if j == "UNCLEAR":
            unclear += 1
        elif ok:
            agree += 1
        else:
            disagree += 1
            print(f"  DISAGREE {v['key']}: primary={v['verdict']} judge2={j}", flush=True)

    total = agree + disagree + unclear
    print(f"\njudge2={args.judge} subset={len(chosen)} (seed {args.seed})")
    print(f"  agree={agree} disagree={disagree} unclear={unclear}")
    if total:
        print(f"  agreement={(agree) / total * 100:.1f}% over graded "
              f"({agree + disagree})")
    if disagree:
        print("  -> consider reporting both judges or hand-checking the disagreements.")

if __name__ == "__main__":
    main()
