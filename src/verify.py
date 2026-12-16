from src.generator import generate
from src.features import _parse_json

def verify_answer(answer, sources):
    """Double-check that every statement in an answer is supported by the evidence passages."""
    passages = "\n\n".join(f'[{i}] {s["text"]}' for i, s in enumerate(sources, 1))
    system = ("You are a strict fact-checker. Check whether EVERY factual statement in the answer is "
              "supported by the passages. Ignore differences in language and ignore citation numbers like [1]. "
              'Return ONLY valid JSON: {"verdict":"supported|partly|unsupported","unsupported":'
              '["each statement that the passages do not support, in a few words"]}.')
    data = _parse_json(generate(f"Answer:\n{answer}\n\nPassages:\n{passages}", system, 1000))
    if not data:
        return {"verdict": "unknown", "unsupported": []}
    verdict = str(data.get("verdict", "")).lower().strip()
    if verdict not in {"supported", "partly", "unsupported"}:
        verdict = "unknown"
    return {"verdict": verdict, "unsupported": [str(x) for x in (data.get("unsupported") or [])][:5]}