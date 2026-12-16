import os
import sys
import json
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.file_reader import read_file  # noqa: E402

TESTSET = "evaluation/testset.json"
UPLOAD_DIR = "data/uploads"
OUT_DIR = "evaluation/results"
os.makedirs(OUT_DIR, exist_ok=True)


def norm(text):
    return re.sub(r"\s+", " ", str(text)).lower().strip()


def load_testset():
    if not os.path.exists(TESTSET):
        raise SystemExit(
            f"{TESTSET} not found. Create 30-50 questions using "
            "evaluation/testset.template.json."
        )
    with open(TESTSET, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise SystemExit("testset.json must contain a non-empty JSON list.")

    for i, q in enumerate(data, start=1):
        if not isinstance(q, dict) or not q.get("question"):
            raise SystemExit(f"Q{i}: missing question.")
        q["answerable"] = bool(q.get("answerable", True))
        q.setdefault("source", "")
        q.setdefault("evidence", [])
        q.setdefault("reference", "")
        if q["answerable"]:
            if not q["source"] or not q["evidence"] or not q["reference"]:
                raise SystemExit(f"Q{i}: answerable questions need source, evidence, and reference.")
        else:
            q["source"] = ""
            q["evidence"] = []
            q["reference"] = ""

    n_ans = sum(q["answerable"] for q in data)
    n_un = len(data) - n_ans
    if not n_ans or not n_un:
        raise SystemExit("Include both answerable and unanswerable questions.")
    print(f"Test questions: {len(data)} ({n_ans} answerable, {n_un} unanswerable)")
    return data


def check_evidence(testset, pages):
    full = {s: norm(" ".join(p.get("text", "") for p in pgs)) for s, pgs in pages.items()}
    problems = 0
    for i, q in enumerate(testset, start=1):
        if not q["answerable"]:
            continue
        if q["source"] not in full or not any(norm(e) in full[q["source"]] for e in q["evidence"]):
            print(f"WARNING Q{i}: evidence phrase not found -> {q['question'][:60]}")
            problems += 1
    if problems:
        print(f"\n{problems} evidence checks failed. Copy exact phrases from the paper.")
    else:
        print("Evidence check OK.")
    return problems


def load_pages(testset):
    sources = sorted({q["source"] for q in testset if q["answerable"]})
    pages = {}
    for source in sources:
        path = os.path.join(UPLOAD_DIR, source)
        if not os.path.exists(path):
            raise SystemExit(f"File not found: {path}. Put the paper in data/uploads/.")
        print(f"Reading {source} ...")
        pages[source] = read_file(path)
    check_evidence(testset, pages)
    return pages
