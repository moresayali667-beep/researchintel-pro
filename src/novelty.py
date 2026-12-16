"""Step 2: Novelty check across uploaded library + arXiv."""
from dataclasses import dataclass, asdict
import json

from src.rag import answer_question
from src.arxiv_fetch import search_arxiv

Verdict = str  # "Likely Novel" | "Partly Explored" | "Already Well Explored"


@dataclass
class SimilarPaper:
    source: str          # "library" or "arxiv"
    title: str
    similarity: float
    abstract: str


@dataclass
class NoveltyReport:
    idea: str
    library_matches: list[SimilarPaper]
    arxiv_matches: list[SimilarPaper]
    gap_analysis: str
    verdict: Verdict
    evidence: str


def _cosine(a, b) -> float:
    num = sum(x * y for x, y in zip(a, b))
    den = (sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5)
    return num / den if den else 0.0


def check_novelty(idea: str, store, arxiv_top_k: int = 5) -> NoveltyReport:
    # 1) Library search
    lib_hits = store.query(idea, top_k=5)
    lib_matches = [
        SimilarPaper(
            source="library",
            title=h.metadata.get("source", "unknown"),
            similarity=float(getattr(h, "score", 0.0)),
            abstract=h.text[:300],
        )
        for h in lib_hits
    ]

    # 2) arXiv search
    arxiv_results = search_arxiv(idea, max_results=arxiv_top_k)
    arxiv_matches = [
        SimilarPaper(
            source="arxiv",
            title=r.get("title", "Untitled"),
            similarity=0.0,  # arXiv API doesn't return cosine; fill later if you have embeddings
            abstract=(r.get("summary") or "")[:300],
        )
        for r in arxiv_results
    ]

    # 3) Ask LLM for gap + verdict
    context = "\n".join(
        [f"[LIB] {m.title}: {m.abstract}" for m in lib_matches]
        + [f"[ARXIV] {m.title}: {m.abstract}" for m in arxiv_matches]
    )
    prompt = f"""Research idea: {idea}

Related work:
{context}

Analyze:
1. Research gap (what is NOT covered).
2. Novelty verdict: one of "Likely Novel", "Partly Explored", "Already Well Explored".
3. Evidence.

Respond strictly in JSON:
{{"gap_analysis": "...", "verdict": "...", "evidence": "..."}}"""

    raw = answer_question(prompt)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {
            "gap_analysis": raw[:500],
            "verdict": "Partly Explored",
            "evidence": raw[:500],
        }

    return NoveltyReport(
        idea=idea,
        library_matches=lib_matches,
        arxiv_matches=arxiv_matches,
        gap_analysis=parsed.get("gap_analysis", ""),
        verdict=parsed.get("verdict", "Partly Explored"),
        evidence=parsed.get("evidence", ""),
    )