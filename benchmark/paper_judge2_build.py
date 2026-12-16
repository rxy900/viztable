#!/usr/bin/env python3
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent
OUT = REPO / "paper_judge2"

WINDOWS = [("gemma4_262144", "g4"), ("qwen3.8_262144", "q256"),
           ("qwen3.8_1048576", "q1m")]
DATASETS = ["co2", "abalone", "wine"]
SUITES = ["wtq", "tablebench"]
MAIN_ENGINES = ["direct", "compute", "auto", "pandasai"]
BATCH = 250
SEED = 42

TEMPLATE = (
    "You are grading whether an ANSWER to a QUESTION is factually correct, "
    "given a\nGROUND TRUTH. The answer must contain the correct value(s) or "
    "facts. A\npartially correct answer or one with a wrong number is "
    "INCORRECT. Reply with\nexactly one line: CORRECT or INCORRECT, and "
    "nothing else.\n\nQUESTION: {question}\nGROUND TRUTH: {reference}\n"
    "ANSWER: {answer}\nVerdict:"
)

NOCOVER_PROD = ("cannot determine", "not possible", "cannot answer",
                "unable to answer", "not available in the provided",
                "does not contain the", "no data", "is empty", "missing")

def _norm_prod(s):
    return re.sub(r"[^0-9a-zA-Z ]", "", str(s).lower()).strip()

def is_mechanical(rec, ood=False):
    ans = str(rec.get("answer") or "")
    if rec.get("error"):
        return "error"
    if ood:
        return "blank" if not ans.strip() else None
    s = _norm_prod(ans)
    if not s:
        return "blank"
    for ph in NOCOVER_PROD:
        if ph in s:
            return f"nocover:{ph}"
    return None

def normalize(s):
    s = re.sub(r"[,\s]+", "", str(s or "")).lower().strip()
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except (ValueError, TypeError):
        return s

def value_match(answer, truth):
    ans = str(answer or "")
    targets = [normalize(t) for t in str(truth).split("|") if normalize(t)]
    if not targets:
        return False
    for span in re.findall(r"\*\*(.+?)\*\*", ans):
        if normalize(span) in targets:
            return True
    nums = re.findall(r"-?\d+(?:\.\d+)?", ans)
    if nums and normalize(nums[-1]) in targets:
        return True
    return False

def blind_id(question, reference, answer):
    h = hashlib.sha256(
        (question + "\x00" + reference + "\x00" + answer).encode()
    ).hexdigest()[:12]
    return h

def write_batches(jdir, packets):
    jdir.mkdir(parents=True, exist_ok=True)
    for old in jdir.glob("packets_batch_*.json"):
        old.unlink()
    random.Random(SEED).shuffle(packets)
    n = 0
    for i in range(0, len(packets), BATCH):
        n += 1
        (jdir / f"packets_batch_{n:03d}.json").write_text(json.dumps(
            {"template": TEMPLATE, "packets": packets[i:i + BATCH]}, indent=1))
    return n

def build_main(dry):
    slots, primary_join = [], {}
    for win, short in WINDOWS:
        for ds in DATASETS:
            bj = json.loads((REPO / "paper_benchmark" / win / "science" / ds
                             / f"benchmark_{ds}_context_cases.json").read_text())
            base = bj["cases"]["baseline"]["engines"]
            vfile = REPO / "paper_benchmark" / win / "science" / ds / \
                "accuracy2" / "glm5.3" / "verdicts.jsonl"
            pv = {(r["engine"], r["id"]): r for r in
                  (json.loads(l) for l in vfile.read_text().splitlines() if l.strip())
                  if r["case"] == "baseline"}
            for eng in MAIN_ENGINES:
                for rec in base[eng]:
                    mech = is_mechanical(rec)
                    slot = {
                        "qid": f"{ds}:{rec['id']}", "scale": short,
                        "engine": eng, "group": rec.get("group", ""),
                        "dataset": ds, "mechanical": mech,
                        "question": rec["question"],
                        "reference": str(rec["ground_truth"]),
                        "answer": str(rec.get("answer") or ""),
                    }
                    if not mech:
                        p = pv.get((eng, rec["id"]))
                        assert p is not None, \
                            f"no glm5.3 baseline verdict: {win}/{ds}/{eng}/{rec['id']}"
                        slot["primary"] = p["verdict"]
                    slots.append(slot)
    assert len(slots) == 1800, f"main slots {len(slots)} != 1800"
    mech = [s for s in slots if s["mechanical"]]
    judgeable = [s for s in slots if not s["mechanical"]]
    unclear = [s for s in judgeable if s["primary"] == "UNCLEAR"]
    print(f"main: {len(slots)} slots | mechanical {len(mech)} "
          f"({Counter(s['mechanical'].split(':')[0] for s in mech)}) | "
          f"judgeable {len(judgeable)} | UNCLEAR primary {len(unclear)}")

    groups = defaultdict(list)
    for s in judgeable:
        groups[blind_id(s["question"], s["reference"], s["answer"])].append(s)
    conflicts = []
    for bid, gs in groups.items():
        vs = {g["primary"] for g in gs}
        if len(vs) > 1:
            conflicts.append((bid, sorted(vs), [g["qid"] for g in gs]))
    print(f"main: {len(groups)} unique contents, "
          f"{len(conflicts)} with conflicting primary verdicts")
    for bid, vs, qs in conflicts:
        print(f"  CONFLICT {bid}: {vs} e.g. {qs[:4]}")
    if dry:
        return
    packets, verdicts = [], []
    for bid, gs in sorted(groups.items()):
        g0 = gs[0]
        packets.append({"blind_id": bid, "qid": g0["qid"], "scale": g0["scale"],
                        "question": g0["question"], "reference": g0["reference"],
                        "answer": g0["answer"]})
        verdicts.append({"blind_id": bid, "qid": g0["qid"], "scale": g0["scale"],
                         "score": 0.0 if g0["primary"] in ("INCORRECT", "UNCLEAR")
                         else 1.0,
                         "note": f"glm5.3 {g0['primary']} "
                                 f"({len(gs)} slot(s))"})
    jdir = OUT / "main"
    nb = write_batches(jdir, packets)
    with (jdir / "verdicts.jsonl").open("w") as fh:
        for v in verdicts:
            fh.write(json.dumps(v) + "\n")
    with (jdir / "slots.jsonl").open("w") as fh:
        for s in slots:
            fh.write(json.dumps(s) + "\n")
    (jdir / "build_meta.json").write_text(json.dumps({
        "built_by": "paper_judge2_build.py", "scope":
        "baseline x {direct,compute,auto,pandasai} x 3 windows x 3 datasets",
        "n_slots": len(slots), "n_mechanical": len(mech), "n_packets": len(packets),
        "n_batches": nb, "n_unclear_primary": len(unclear),
        "n_content_conflicts": len(conflicts), "seed": SEED,
        "primary": "paper_benchmark/<win>/science/<ds>/accuracy2/glm5.3",
        "contract": "binary CORRECT/INCORRECT (JUDGE_RUNBOOK sec.1)",
    }, indent=1))
    print(f"main: wrote {len(packets)} packets in {nb} batches -> {jdir}")

def build_ood(dry):
    slots = []
    for win, short in WINDOWS:
        for suite in SUITES:
            bj = json.loads((REPO / "paper_benchmark_phase1" / win / "science"
                             / suite / f"benchmark_{suite}_context_cases.json"
                             ).read_text())
            core = bj["cases"]["core"]["engines"]
            for eng in MAIN_ENGINES:
                for rec in core[eng]:
                    ans = str(rec.get("answer") or "")
                    truth = str(rec["ground_truth"])
                    slot = {
                        "qid": f"{suite}:{rec['id']}", "scale": short,
                        "engine": eng, "group": rec.get("group", ""),
                        "suite": suite, "question": rec["question"],
                        "reference": truth, "answer": ans,
                        "value": value_match(ans, truth),
                    }
                    slot["mechanical"] = is_mechanical(rec, ood=True)
                    slots.append(slot)
    assert len(slots) == 2316, f"ood slots {len(slots)} != 2316"

    deltas = {}
    for win, short in WINDOWS:
        for suite in SUITES:
            agg = json.loads((REPO / "paper_benchmark" / win / "external" / suite
                              / f"{suite}__core.json").read_text())["pooled"]
            agg["pandasai"] = json.loads(
                (REPO / "paper_benchmark" / win / "external" / suite
                 / f"{suite}__pandasai.json").read_text()
            )["pooled"]["pandasai"]
            for eng in MAIN_ENGINES:
                mine = sum(1 for s in slots if s["scale"] == short
                           and s["suite"] == suite and s["engine"] == eng
                           and s["value"])
                pub = agg[eng][0]
                deltas[f"{short}/{suite}/{eng}"] = {
                    "substrate_value_correct": mine,
                    "published_value_correct": pub,
                    "substrate_n": sum(1 for s in slots
                                       if s["scale"] == short
                                       and s["suite"] == suite
                                       and s["engine"] == eng),
                    "published_n": agg[eng][1]}
                if mine != pub:
                    print(f"  delta {short}/{suite}/{eng}: "
                          f"substrate {mine} vs published {pub}")
    print("ood: substrate value vs published deltas recorded "
          f"({sum(1 for v in deltas.values() if v['substrate_value_correct'] != v['published_value_correct'])} of "
          f"{len(deltas)} cells differ)")
    mech = [s for s in slots if s["mechanical"]]
    judgeable = [s for s in slots if not s["mechanical"]]
    print(f"ood: {len(slots)} slots | mechanical {len(mech)} | "
          f"judgeable {len(judgeable)} | value-correct (judgeable) "
          f"{sum(s['value'] for s in judgeable)}")
    groups = defaultdict(list)
    for s in judgeable:
        groups[blind_id(s["question"], s["reference"], s["answer"])].append(s)
    bad = [(b, {g['value'] for g in gs}) for b, gs in groups.items()
           if len({g["value"] for g in gs}) > 1]
    assert not bad, f"content groups with conflicting value verdicts: {bad[:3]}"
    if dry:
        return
    packets, verdicts = [], []
    for bid, gs in sorted(groups.items()):
        g0 = gs[0]
        packets.append({"blind_id": bid, "qid": g0["qid"], "scale": g0["scale"],
                        "question": g0["question"], "reference": g0["reference"],
                        "answer": g0["answer"]})
        verdicts.append({"blind_id": bid, "qid": g0["qid"], "scale": g0["scale"],
                         "score": 1.0 if g0["value"] else 0.0,
                         "note": f"value metric ({len(gs)} slot(s))"})
    jdir = OUT / "ood"
    nb = write_batches(jdir, packets)
    with (jdir / "verdicts.jsonl").open("w") as fh:
        for v in verdicts:
            fh.write(json.dumps(v) + "\n")
    with (jdir / "slots.jsonl").open("w") as fh:
        for s in slots:
            fh.write(json.dumps(s) + "\n")
    (jdir / "build_meta.json").write_text(json.dumps({
        "built_by": "paper_judge2_build.py",
        "scope": "core cells {direct,compute,auto,pandasai} x {wtq,tablebench} "
                 "x 3 windows",
        "n_slots": len(slots), "n_mechanical": len(mech),
        "n_packets": len(packets), "n_batches": nb, "seed": SEED,
        "substrate": "paper_benchmark_phase1; "
                     "115/119 WTQ, 78/87 TableBench after table-load skips)",
        "value_vs_published": deltas,
        "primary": "mechanical value metric (run_wtq_hitab.py value_match) "
                   "recomputed on the substrate",
        "contract": "binary CORRECT/INCORRECT ",
    }, indent=1))
    print(f"ood: wrote {len(packets)} packets in {nb} batches -> {jdir}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", choices=["main", "ood"], default=None)
    args = ap.parse_args()
    if args.only in (None, "main"):
        build_main(args.dry_run)
    if args.only in (None, "ood"):
        build_ood(args.dry_run)

if __name__ == "__main__":
    main()
