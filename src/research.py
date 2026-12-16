import re, time
from collections import Counter
from src.generator import generate
from src.rag import lang_name
from src.features import _parse_json, search_source, _collect
from src.arxiv_fetch import search_arxiv

STANCES = {"supports", "contradicts", "mixed", "not_mentioned"}

# ---------- Paper-wise claim table ----------

def claim_table(store, claim, sources, language="English", per_paper=3, min_score=0.2):
    """For one claim, say what each selected paper says: supports / contradicts / mixed / not mentioned."""
    groups = {}
    for src in sources:
        hits = [r for r in search_source(store, claim, src, per_paper) if r["score"] >= min_score]
        if hits: groups[src] = hits
    llm = {}
    index = {}
    if groups:
        plist, lines, n = list(groups), [], 0
        for pno, src in enumerate(plist, 1):
            lines.append(f"### PAPER {pno}: {src}")
            for r in groups[src]:
                n += 1
                index[n] = (src, r)
                lines.append(f'[{n}] (page {r["page"]}) {r["text"][:500]}')
        system = ("You compare one claim against several research papers. For EACH paper, judge ONLY from that "
                  "paper's own passages whether it supports the claim, contradicts it, is mixed, or does not "
                  "address it. Return ONLY valid JSON: "
                  '{"papers":[{"paper":1,"stance":"supports|contradicts|mixed|not_mentioned",'
                  '"confidence":0-100,"passage":3,"note":"one sentence"}]} with one object per paper. '
                  f'"passage" is the number of the passage that best shows the stance. '
                  f"Write each note in {lang_name(language)}. Do not use outside knowledge.")
        data = _parse_json(generate(f"Claim: {claim}\n\n" + "\n".join(lines), system, 3000)) or {}
        for p in data.get("papers", []):
            try:
                llm[plist[int(p.get("paper")) - 1]] = p
            except Exception:
                continue
    rows = []
    for src in sources:
        if src not in groups:
            rows.append({"paper": src, "stance": "not_mentioned", "confidence": 0, "page": "",
                         "note": "", "evidence": ""})
            continue
        p = llm.get(src)
        if not p:
            rows.append({"paper": src, "stance": "unclear", "confidence": 0, "page": groups[src][0]["page"],
                         "note": "The AI answer for this paper could not be read. Try again.",
                         "evidence": groups[src][0]["text"]})
            continue
        stance = str(p.get("stance", "")).lower().strip()
        if stance not in STANCES: stance = "unclear"
        try: conf = max(0, min(100, int(re.findall(r"\d+", str(p.get("confidence", 0)))[0])))
        except Exception: conf = 0
        ev = groups[src][0]
        try:
            owner, cand = index[int(p.get("passage"))]
            if owner == src: ev = cand
        except Exception:
            pass
        rows.append({"paper": src, "stance": stance, "confidence": conf, "page": ev["page"],
                     "note": str(p.get("note", "")), "evidence": ev["text"]})
    return {"rows": rows, "counts": dict(Counter(r["stance"] for r in rows))}

# ---------- Novelty check ----------

def _arxiv_queries(idea):
    system = ('Return ONLY JSON {"queries":["...","...","..."]}: three short English search queries '
              "(2 to 4 plain words each, no punctuation) that would find prior work on this research idea on arXiv.")
    data = _parse_json(generate(idea, system, 500)) or {}
    qs = [str(q).strip() for q in data.get("queries", []) if str(q).strip()][:3]
    return qs or [" ".join(re.findall(r"[A-Za-z0-9\-]+", idea)[:4])]

def _arxiv_expr(query):
    words = re.findall(r"[A-Za-z0-9\-]+", query)[:4]
    return " AND all:".join(words)

def novelty_check(store, idea, language="English", per_query=5, min_score=0.2):
    """Search the user's library and arXiv for work close to the idea, then judge how new the idea looks."""
    library = [r for r in store.search(idea, k=6) if r["score"] >= min_score] if store.chunks else []
    papers, seen, notes = [], set(), []
    for i, q in enumerate(_arxiv_queries(idea)):
        expr = _arxiv_expr(q)
        if not expr: continue
        try:
            if i: time.sleep(3)
            for p in search_arxiv(expr, per_query):
                if p["arxiv_id"] not in seen:
                    seen.add(p["arxiv_id"]); papers.append(p)
        except Exception as e:
            notes.append(f"arXiv search failed: {e}")
            break
    if not papers and not library:
        return {"verdict": "Unknown", "report": "No related work was found in arXiv or your library. "
                "This does not prove the idea is new. Try describing it with more technical keywords.",
                "arxiv": [], "library": [], "notes": notes}
    parts = [f"Research idea: {idea}", "", "PASSAGES FROM THE USER'S LIBRARY:"]
    parts += [f'[L{i}] {r["source"]}, page {r["page"]}: {r["text"][:500]}' for i, r in enumerate(library, 1)] or ["(none)"]
    parts += ["", "ARXIV PAPERS FOUND:"]
    parts += [f'[A{i}] {p["title"]} (arXiv:{p["arxiv_id"]}, {p["date"][:4]}): {p["summary"][:600]}'
              for i, p in enumerate(papers, 1)] or ["(none)"]
    system = (f"You help a student judge how new a research idea is. You only see a small sample of related work "
              f"(arXiv and the student's library), so NEVER claim that nothing exists. Write in {lang_name(language)}. "
              f"The very first line must be exactly one of: VERDICT: Likely novel / VERDICT: Partly explored / "
              f"VERDICT: Already well explored. Then use Markdown with these headings: '## Closest existing work' "
              f"(cite [A1] or [L1] and the title), '## What is already covered', '## What may still be new' "
              f"(2-4 concrete angles to differentiate the idea), '## Caution' (one or two sentences). "
              f"Base everything only on the supplied items.")
    raw = generate("\n".join(parts), system, 3000)
    m = re.search(r"VERDICT:\s*(Likely novel|Partly explored|Already well explored)", raw, flags=re.I)
    verdict = m.group(1).capitalize() if m else "Unknown"
    report = re.sub(r"^\s*VERDICT:.*\n?", "", raw, count=1, flags=re.I).strip()
    return {"verdict": verdict, "report": report, "arxiv": papers, "library": library, "notes": notes}

# ---------- BibTeX for arXiv papers ----------

def bibtex(paper):
    authors = " and ".join(paper.get("authors") or []) or "Unknown"
    year = (paper.get("date") or "")[:4] or "n.d."
    first = (paper["authors"][0].split()[-1] if paper.get("authors") else "arxiv")
    key = re.sub(r"[^A-Za-z0-9]", "", first) + year + re.sub(r"[^A-Za-z0-9]", "", paper["arxiv_id"].split("v")[0])
    return ("@article{" + key + ",\n"
            "  title={" + paper["title"] + "},\n"
            "  author={" + authors + "},\n"
            "  year={" + year + "},\n"
            "  journal={arXiv preprint arXiv:" + paper["arxiv_id"] + "},\n"
            "  url={https://arxiv.org/abs/" + paper["arxiv_id"] + "}\n}")

# ---------- Literature review ----------

LIT_QUERIES = ["research problem and motivation", "methods models and datasets used",
               "main results and findings", "limitations and future work"]

def literature_review(store, sources, language="English"):
    """Draft a short literature review from the selected papers, with a list of source passages."""
    passages = _collect(store, sources, LIT_QUERIES, 3)[:40]
    if not passages: raise ValueError("No passages found for the selected papers.")
    prompt = (f"Write a short literature review in {lang_name(language)} using Markdown with these headings: "
              f"## Introduction, ## Themes and approaches, ## Comparison of findings, "
              f"## Limitations and research gaps, ## Conclusion. Cite the passages with numbers like [3]. "
              f"Mention which paper each point comes from. Use only the passages and do not invent results.\n\n"
              + "\n\n".join(f'[{i}] {r["source"]}, page {r["page"]}: {r["text"][:600]}'
                             for i, r in enumerate(passages, 1)))
    text = generate(prompt, "You are an academic writing assistant. Stay faithful to the supplied passages.", 3500)
    refs = "\n".join(f'[{i}] {r["source"]}, page {r["page"]}' for i, r in enumerate(passages, 1))
    return {"report": text.strip() + "\n\n## Source passages\n" + refs}