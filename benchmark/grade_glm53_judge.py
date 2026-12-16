#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from collections import OrderedDict

LABEL = "glm5.3"
JUDGE_MODEL = (
    "zai-org/GLM-5.3 (assistant-as-judge, deterministic single pass, engine-blind)"
)
STORE_ROOT = os.path.abspath(os.environ.get(
    "VIZTABLE_JUDGE_STORE",
    os.path.join(os.path.dirname(__file__), "paper_benchmark")))
CACHE_PATH = os.path.join(STORE_ROOT, "glm53_content_cache.jsonl")
PENDING_PATH = os.path.join(STORE_ROOT, "glm53_pending_unique.jsonl")
CHUNK_DIR = os.path.join(STORE_ROOT, "glm53_chunks")

WINDOWS = ("gemma4_262144", "qwen3.8_262144", "qwen3.8_1048576")
DATASETS = ("co2", "abalone", "wine")
COMBOS = [(w, ds) for w in WINDOWS for ds in DATASETS]

def norm(s):
    return re.sub(r"[^0-9a-zA-Z ]", "", str(s).lower()).strip()

def nocover(a):
    s = norm(a)
    if not s:
        return True
    return any(
        x in s
        for x in (
            "cannot determine",
            "not possible",
            "cannot answer",
            "unable to answer",
            "not available in the provided",
            "does not contain the",
            "no data",
            "is empty",
            "missing",
        )
    )

def combo_json(win, ds):
    return os.path.join(
        STORE_ROOT, win, "science", ds, f"benchmark_{ds}_context_cases.json"
    )

def outdir_for(win, ds):
    return os.path.join(STORE_ROOT, win, "science", ds, "accuracy2", LABEL)

def hkey(question, gt, answer):
    return hashlib.sha256(f"{question}\x1f{gt}\x1f{answer}".encode("utf-8")).hexdigest()

def load_done(vpath):
    done = set()
    if os.path.exists(vpath):
        for line in open(vpath):
            try:
                r = json.loads(line)
                done.add((r["case"], r["engine"], r["id"]))
            except Exception:
                pass
    return done

def load_cache():
    c = {}
    if os.path.exists(CACHE_PATH):
        for line in open(CACHE_PATH):
            try:
                r = json.loads(line)
                c[r["hash"]] = r["verdict"]
            except Exception:
                pass
    return c

def append_verdict(vpath, case, engine, qid, group, verdict):
    with open(vpath, "a") as out:
        out.write(
            json.dumps(
                {
                    "case": case,
                    "engine": engine,
                    "id": qid,
                    "group": group,
                    "verdict": verdict,
                }
            )
            + "\n"
        )
        out.flush()

def recompute_summary(json_path, vpath):
    data = json.load(open(json_path))
    agg = {}
    for line in open(vpath):
        try:
            r = json.loads(line)
        except Exception:
            continue
        agg.setdefault((r["case"], r["engine"]), [0, 0])
        agg[(r["case"], r["engine"])][1] += 1
        if r["verdict"] == "CORRECT":
            agg[(r["case"], r["engine"])][0] += 1
    per_case = OrderedDict()
    for case in data["cases"]:
        per_case[case] = {
            eng: f"{c}/{n}" for (cs, eng), (c, n) in agg.items() if cs == case
        }
    with open(os.path.join(os.path.dirname(vpath), "summary.json"), "w") as f:
        json.dump(per_case, f, indent=2)
    return per_case

def iter_records(data, case_filter=None):
    for case, cinfo in data["cases"].items():
        if case_filter and case_filter not in case:
            continue
        for engine, items in cinfo["engines"].items():
            for it in items:
                yield case, engine, it

def cmd_plan(case_filter):
    cache = load_cache()
    pending = {}
    stats = []
    for win, ds in COMBOS:
        jp = combo_json(win, ds)
        if not os.path.exists(jp):
            print(f"!! missing {jp}")
            continue
        data = json.load(open(jp))
        od = outdir_for(win, ds)
        os.makedirs(od, exist_ok=True)
        jm = os.path.join(od, "judge.json")
        if not os.path.exists(jm):
            with open(jm, "w") as f:
                json.dump(
                    {
                        "label": LABEL,
                        "model": JUDGE_MODEL,
                        "api_base": "in-process (GLM-5.3 agent)",
                        "protocol": "engine-blind content judging; nocover refusal shortcut; "
                        "strict rubric; deterministic single pass; identical content "
                        "judged once via content cache",
                        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                    },
                    f,
                    indent=2,
                )
        vpath = os.path.join(od, "verdicts.jsonl")
        done = load_done(vpath)
        mech = cached = already = pend = 0
        lines = []
        for case, engine, it in iter_records(data, case_filter):
            key = (case, engine, it["id"])
            if key in done:
                already += 1
                continue
            ans = str(it.get("answer") or "")
            if nocover(ans):
                lines.append(
                    json.dumps(
                        {
                            "case": case,
                            "engine": engine,
                            "id": it["id"],
                            "group": it["group"],
                            "verdict": "INCORRECT",
                        }
                    )
                )
                mech += 1
                continue
            h = hkey(it["question"], str(it.get("ground_truth")), ans)
            if h in cache:
                lines.append(
                    json.dumps(
                        {
                            "case": case,
                            "engine": engine,
                            "id": it["id"],
                            "group": it["group"],
                            "verdict": cache[h],
                        }
                    )
                )
                cached += 1
                continue
            pend += 1
            if h not in pending:
                pending[h] = {
                    "hash": h,
                    "dataset": ds,
                    "question": it["question"],
                    "ground_truth": str(it.get("ground_truth")),
                    "answer": ans,
                }
        if lines:
            with open(vpath, "a") as out:
                out.write("\n".join(lines) + "\n")
                out.flush()
        recompute_summary(jp, vpath)
        stats.append((win, ds, already, mech, cached, pend))
    with open(PENDING_PATH, "w") as f:
        for h, rec in sorted(pending.items()):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"{'window':16s} {'ds':8s} {'already':>7s} {'mech':>5s} {'cached':>7s} {'pending':>8s}"
    )
    for s in stats:
        print(f"{s[0]:16s} {s[1]:8s} {s[2]:7d} {s[3]:5d} {s[4]:7d} {s[5]:8d}")
    print(f"unique content records awaiting judgment: {len(pending)}")
    print(f"pending file: {PENDING_PATH}")

def cmd_apply(judgment_paths, case_filter=None):
    verd = {}
    bad = 0
    for path in judgment_paths:
        if not os.path.exists(path):
            print(f"!! missing judgments file {path}")
            continue
        for line in open(path):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if (
                len(parts) != 2
                or parts[1].upper() not in ("CORRECT", "INCORRECT")
                or len(parts[0]) != 64
            ):
                bad += 1
                continue
            verd[parts[0]] = parts[1].upper()
    print(f"parsed {len(verd)} unique verdicts ({bad} malformed lines ignored)")
    if not verd:
        return
    with open(CACHE_PATH, "a") as cf:
        for h, v in sorted(verd.items()):
            cf.write(json.dumps({"hash": h, "verdict": v}) + "\n")
        cf.flush()
    cache = load_cache()
    total_written = 0
    for win, ds in COMBOS:
        jp = combo_json(win, ds)
        if not os.path.exists(jp):
            continue
        data = json.load(open(jp))
        vpath = os.path.join(outdir_for(win, ds), "verdicts.jsonl")
        os.makedirs(os.path.dirname(vpath), exist_ok=True)
        done = load_done(vpath)
        lines = []
        for case, engine, it in iter_records(data, case_filter):
            key = (case, engine, it["id"])
            if key in done:
                continue
            ans = str(it.get("answer") or "")
            if nocover(ans):
                lines.append(
                    json.dumps(
                        {
                            "case": case,
                            "engine": engine,
                            "id": it["id"],
                            "group": it["group"],
                            "verdict": "INCORRECT",
                        }
                    )
                )
                continue
            h = hkey(it["question"], str(it.get("ground_truth")), ans)
            if h in cache:
                lines.append(
                    json.dumps(
                        {
                            "case": case,
                            "engine": engine,
                            "id": it["id"],
                            "group": it["group"],
                            "verdict": cache[h],
                        }
                    )
                )
        if lines:
            with open(vpath, "a") as out:
                out.write("\n".join(lines) + "\n")
                out.flush()
            recompute_summary(jp, vpath)
        total_written += len(lines)
    print(f"flushed {total_written} verdicts into the store's accuracy2/{LABEL}/ dirs")

def cmd_status(case_filter):
    grand_tot = grand_done = 0
    for win, ds in COMBOS:
        jp = combo_json(win, ds)
        if not os.path.exists(jp):
            continue
        data = json.load(open(jp))
        vpath = os.path.join(outdir_for(win, ds), "verdicts.jsonl")
        done = load_done(vpath)
        tot = sum(1 for _ in iter_records(data, case_filter))
        dn = sum(1 for (c, e, i) in done if not case_filter or case_filter in c)
        grand_tot += tot
        grand_done += dn
        print(f"{win:16s} {ds:8s} {dn:5d}/{tot:<5d}")
    print(f"TOTAL {grand_done}/{grand_tot}")
    if os.path.exists(PENDING_PATH):
        n = sum(1 for _ in open(PENDING_PATH))
        print(f"pending unique records (last plan): {n}")

def binom_p_two_sided(k, n):
    if n == 0:
        return 1.0
    p = 0.5
    pmf = [math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(n + 1)]
    return min(1.0, sum(v for v in pmf if v <= pmf[k] * (1 + 1e-9)))

def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return binom_p_two_sided(min(b, c), n)

def baseline_matrix(win, case_filter="baseline"):
    import collections

    mat = collections.defaultdict(dict)
    meta = {}
    for ds in DATASETS:
        jp = combo_json(win, ds)
        if not os.path.exists(jp):
            continue
        data = json.load(open(jp))
        vpath = os.path.join(outdir_for(win, ds), "verdicts.jsonl")
        verdicts = {}
        for line in open(vpath):
            r = json.loads(line)
            verdicts[(r["case"], r["engine"], r["id"])] = r["verdict"]
        for case, engine, it in iter_records(data, case_filter):
            v = verdicts.get((case, engine, it["id"]))
            qid = f"{ds}:{it['id']}"
            mat[engine][qid] = 1 if v == "CORRECT" else 0
            meta[qid] = ds
    return mat, meta

def paired_bootstrap_ci(mat, engine, b=10000, seed=0):
    qids = sorted(mat[engine])
    v = [mat[engine][q] for q in qids]
    n = len(v)
    if n == 0:
        return None
    rng = random.Random(seed)
    accs = []
    for _ in range(b):
        accs.append(sum(v[rng.randrange(n)] for _ in range(n)) / n)
    accs.sort()
    return sum(v) / n, accs[int(0.025 * b)], accs[int(0.975 * b) - 1]

def cmd_tables(case_filter):
    for win in WINDOWS:
        mat, _ = baseline_matrix(win, case_filter)
        print(f"\n=== {win} (case={case_filter}) ===")
        engines = [
            e for e in ("compute", "direct", "auto", "pandasai") if e in mat
        ]
        per_ds = {}
        for eng in engines:
            per_ds[eng] = {}
            for ds in DATASETS:
                vals = [v for q, v in mat[eng].items() if q.startswith(ds + ":")]
                if vals:
                    per_ds[eng][ds] = f"{sum(vals)}/{len(vals)}"
        hdr = (
            f"{'engine':9s}"
            + "".join(f"{ds:>12s}" for ds in DATASETS)
            + f"{'pooled':>14s}  {'95% CI (paired bootstrap)':>24s}"
        )
        print(hdr)
        for eng in engines:
            ci = paired_bootstrap_ci(mat, eng)
            tot = sum(mat[eng].values())
            n = len(mat[eng])
            pooled = f"{tot}/{n} ({100 * tot / n:.1f}%)" if n else "-"
            cistr = f"[{100 * ci[1]:.1f}, {100 * ci[2]:.1f}]" if ci else ""
            row = (
                f"{eng:9s}"
                + "".join(f"{per_ds[eng].get(ds, '-'):>12s}" for ds in DATASETS)
                + f"{pooled:>14s}  {cistr:>24s}"
            )
            print(row)
        if "auto" in mat:
            print(
                "McNemar exact tests vs auto (b = auto correct/other wrong, c = converse):"
            )
            for eng in engines:
                if eng == "auto":
                    continue
                common = sorted(set(mat["auto"]) & set(mat[eng]))
                b = sum(1 for q in common if mat["auto"][q] == 1 and mat[eng][q] == 0)
                c = sum(1 for q in common if mat["auto"][q] == 0 and mat[eng][q] == 1)
                p = mcnemar_exact(b, c)
                print(f"  auto vs {eng:9s}: b={b:3d} c={c:3d}  p={p:.4f}")

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_plan = sub.add_parser(
        "plan", help="write mechanical/cached verdicts; export unique pending content"
    )
    p_plan.add_argument("--case", default="baseline")
    p_apply = sub.add_parser(
        "apply", help="ingest hash|VERDICT lines and flush verdicts"
    )
    p_apply.add_argument("judgments", nargs="+")
    p_apply.add_argument("--case", default=None)
    p_status = sub.add_parser("status", help="graded/total report")
    p_status.add_argument("--case", default=None)
    p_tab = sub.add_parser("tables", help="baseline judge tables + CIs + McNemar")
    p_tab.add_argument("--case", default="baseline")
    a = ap.parse_args()
    if a.cmd == "plan":
        cmd_plan(a.case)
    elif a.cmd == "apply":
        cmd_apply(a.judgments, a.case)
    elif a.cmd == "status":
        cmd_status(a.case)
    elif a.cmd == "tables":
        cmd_tables(a.case)

if __name__ == "__main__":
    main()
