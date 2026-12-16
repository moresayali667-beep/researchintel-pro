"""Step 1: Paper-wise claim verification with evidence, page citations, verdicts."""
from dataclasses import dataclass, asdict
from typing import Literal

from src.rag import answer_question  # reuse your RAG pipeline

Verdict = Literal["Agree", "Contradict", "Not Mentioned"]


@dataclass
class ClaimResult:
    paper: str
    verdict: Verdict
    evidence: str
    page_citations: str
    confidence: float  # 0.0 - 1.0
    source_snippet: str

    def to_row(self):
        return asdict(self)


PROMPT_TEMPLATE = """You are a research claim verifier.
RESEARCH CLAIM: {claim}

PAPER CONTENT (with page markers like [page 3]):
{context}

Instructions:
1. Decide if the paper AGREES / CONTRADICTS / does NOT MENTION the claim.
2. Quote the exact supporting evidence.
3. List page numbers where evidence appears.
4. Give a confidence score 0.0-1.0.

Respond in strict JSON:
{{"verdict": "Agree|Contradict|Not Mentioned",
  "evidence": "...",
  "page_citations": "p.3, p.7",
  "confidence": 0.87}}
"""


def verify_claim_against_paper(claim: str, paper_name: str, store) -> ClaimResult:
    """Run the claim against one paper's indexed chunks."""
    import json

    # Retrieve top chunks scoped to this paper
    retrieved = store.query(claim, top_k=5, filter={"source": paper_name})
    context = "\n\n".join(
        f"[page {c.metadata.get('page', '?')}] {c.text}" for c in retrieved
    )

    raw = answer_question(PROMPT_TEMPLATE.format(claim=claim, context=context))
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {
            "verdict": "Not Mentioned",
            "evidence": raw[:400],
            "page_citations": "?",
            "confidence": 0.0,
        }

    return ClaimResult(
        paper=paper_name,
        verdict=parsed.get("verdict", "Not Mentioned"),
        evidence=parsed.get("evidence", ""),
        page_citations=parsed.get("page_citations", "?"),
        confidence=float(parsed.get("confidence", 0.0)),
        source_snippet=context[:500],
    )


def verify_claim_all_papers(claim: str, paper_names: list[str], store) -> list[ClaimResult]:
    return [verify_claim_against_paper(claim, p, store) for p in paper_names]