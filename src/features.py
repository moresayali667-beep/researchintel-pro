import json, re
from src.rag import build_context, lang_name, NOT_FOUND
from src.generator import generate

ASPECTS = {
    "Problem": "What problem or research gap does this paper address?",
    "Method": "What methods, models, or datasets are used?",
    "Results": "What are the main findings or results?",
    "Limitations": "What limitations or future work are mentioned?"
}

VERDICTS = {"supports", "contradicts", "neutral", "insufficient"}

def search_source(store, query, source, k=8):
    return [r for r in store.search(query, k=max(k * 5, 30)) if r["source"] == source][:k]

def _unique(results):
    seen, unique = set(), []
    for r in results:
        key = (r["source"], r["page"], r["text"])
        if key not in seen:
            seen.add(key); unique.append(r)
    return unique

def _collect(store, sources, queries, per_query):
    found = []
    for source in sources:
        for q in queries:
            found.extend(search_source(store, q, source, per_query))
    return _unique(found)

def summarize_document(store, source, language="English"):
    unique = _collect(store, [source], list(ASPECTS.values()), 3)
    if not unique: raise ValueError("No indexed passages found for this paper.")
    prompt = (f"Create a concise academic summary in {lang_name(language)} with headings "
              f"Problem, Method, Results, Limitations. Cite claims using passage numbers.\n\n"
              + build_context(unique))
    return {"source": source,
            "summary": generate(prompt, "Use only supplied passages. Do not invent details.", 1200),
            "sources": [{"source": r["source"], "page": r["page"]} for r in unique]}

def compare_documents(store, sources, language="English"):
    passages = _collect(store, sources, ["problem method results dataset findings limitations"], 5)
    if not passages: raise ValueError("No passages found for selected papers.")
    prompt = (f"Write in {lang_name(language)}. Compare these papers in a Markdown table with columns "
              f"Aspect and one column per paper. Cover problem, method, data, results, limitations. "
              f"Cite each paper's passages.\n\n" + build_context(passages))
    return {"sources": sources,
            "comparison": generate(prompt, "Compare only the supplied passages; do not infer missing facts.", 1600)}

# ---------- Claim verification ----------

def _parse_json(text):
    text = re.sub(r"```(?:json)?", "", text or "").strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m: return None
    try: return json.loads(m.group(0))
    except Exception: return None

def _confidence(value):
    digits = re.findall(r"\d+", str(value))
    return max(0, min(100, int(digits[0]))) if digits else 0

def verify_claim(store, claim, language="English", k=8, min_score=0.15):
    results = [r for r in store.search(claim, k=k) if r["score"] >= min_score]
    if not results:
        return {"verdict": "insufficient", "confidence": 0, "evidence": [],
                "explanation": NOT_FOUND.get(language, NOT_FOUND["English"])}
    system = (f"You are a careful fact-checking assistant for research papers. Judge the claim ONLY "
              f"from the supplied passages. Return ONLY valid JSON, no markdown, with keys: "
              f'"verdict" (one of supports, contradicts, neutral, insufficient), '
              f'"confidence" (integer 0-100), '
              f'"explanation" (2-4 sentences in {lang_name(language)}), '
              f'"evidence" (list of objects with "passage" (the passage number), '
              f'"stance" (supports, contradicts or neutral) and "note" (one sentence in {lang_name(language)})). '
              f"If passages disagree, choose the majority view and mention the conflict. "
              f"Use insufficient when the passages do not address the claim.")
    prompt = f"Claim: {claim}\n\nPassages:\n{build_context(results)}"
    raw = generate(prompt, system, 1500)
    data = _parse_json(raw)
    if not data:
        return {"verdict": "unknown", "confidence": 0, "evidence": [], "explanation": raw}
    verdict = str(data.get("verdict", "")).lower().strip()
    if verdict not in VERDICTS: verdict = "insufficient"
    evidence = []
    for e in data.get("evidence", []) or []:
        try:
            r = results[int(e.get("passage")) - 1]
        except Exception:
            continue
        stance = str(e.get("stance", "neutral")).lower()
        evidence.append({"stance": stance if stance in VERDICTS else "neutral",
                         "note": str(e.get("note", "")), "source": r["source"],
                         "page": r["page"], "text": r["text"]})
    return {"verdict": verdict, "confidence": _confidence(data.get("confidence", 0)),
            "explanation": str(data.get("explanation", "")), "evidence": evidence}

# ---------- Research gap finder ----------

GAP_QUERIES = ["limitations and future work", "open problems challenges and research gaps",
               "methods datasets and experiments used"]

def find_research_gaps(store, sources, language="English"):
    passages = _collect(store, sources, GAP_QUERIES, 4)
    if not passages: raise ValueError("No passages found for the selected papers.")
    prompt = (f"Write in {lang_name(language)} using Markdown with these headings: "
              f"1. Common themes, 2. Limitations the authors mention, 3. Research gaps (what is not "
              f"yet covered), 4. Project ideas to fill these gaps. Cite passage numbers for facts. "
              f"Label gaps and ideas clearly as suggestions drawn from the passages.\n\n"
              + build_context(passages))
    return {"sources": sources,
            "report": generate(prompt, "Use only supplied passages for facts; do not invent results.", 2000)}

# ---------- Reliability check ----------

RELIABILITY_QUERIES = ["dataset size and number of participants or samples",
                       "baselines and comparison with existing methods",
                       "evaluation metrics and statistical significance",
                       "code or data availability and reproducibility",
                       "limitations and threats to validity"]

def reliability_check(store, source, language="English"):
    passages = _collect(store, [source], RELIABILITY_QUERIES, 3)
    if not passages: raise ValueError("No indexed passages found for this paper.")
    prompt = (f"Write in {lang_name(language)} using Markdown. Assess how reliable this paper looks, "
              f"using only the passages. Give a table with columns Criterion, Rating "
              f"(Strong / Moderate / Weak / Not reported), Evidence (passage numbers). Criteria: "
              f"Dataset or sample size, Baselines or comparison, Evaluation metrics, Statistical rigor, "
              f"Reproducibility (code or data shared), Limitations acknowledged. Then add a short "
              f"'Overall' line and a short 'Things to verify yourself' list. If something is missing "
              f"write Not reported (it may simply not be in the indexed text). Do not guess.\n\n"
              + build_context(passages))
    return {"source": source,
            "report": generate(prompt, "Be cautious and evidence-based; never invent details.", 1800)}