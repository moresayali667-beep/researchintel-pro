import json, re
from src.generator import generate
from src.rag import lang_name

def _context(store, source, max_chars=9000):
    chunks = [c for c in store.chunks if c["source"] == source]
    step = max(1, len(chunks) // 12)
    out, size = [], 0
    for c in chunks[::step]:
        piece = f'[page {c["page"]}] {c["text"]}'
        if size + len(piece) > max_chars: break
        out.append(piece); size += len(piece)
    return "\n\n".join(out)

def _json_list(text):
    m = re.search(r"\[.*\]", text or "", re.S)
    if not m: return []
    try: return json.loads(m.group(0))
    except Exception: return []

def _ask(store, source, task, language, max_tokens=2500):
    system = (f"You are a study assistant. Use ONLY the supplied passages from the paper. "
              f"Write in {lang_name(language)}; keep technical terms in English where natural. {task}")
    return generate(f"Paper: {source}\n\nPassages:\n{_context(store, source)}", system, max_tokens=max_tokens)

def make_flashcards(store, source, n, language):
    task = (f"Make {n} flashcards. Output ONLY a JSON list like "
            '[{"q": "question", "a": "short answer", "page": 3}]. No extra text.')
    cards = _json_list(_ask(store, source, task, language))
    return [c for c in cards if isinstance(c, dict) and c.get("q") and c.get("a")]

def make_quiz(store, source, n, language):
    task = (f"Make {n} multiple-choice questions with exactly 4 options. Output ONLY a JSON list like "
            '[{"q": "question", "options": ["A", "B", "C", "D"], "answer": 0, "explanation": "why"}] '
            "where answer is the index (0 to 3) of the correct option. No extra text.")
    qs = _json_list(_ask(store, source, task, language, 3500))
    ok = []
    for q in qs:
        try:
            if q["q"] and len(q["options"]) >= 2 and 0 <= int(q["answer"]) < len(q["options"]):
                q["answer"] = int(q["answer"]); ok.append(q)
        except Exception:
            continue
    return ok

def explain_simply(store, source, level, language):
    task = (f"Explain this paper for a {level} reader: the problem, the method, the main results and why it "
            "matters. Use short headings and bullet points. Mention page numbers like (page 3).")
    return _ask(store, source, task, language, 2000)

def exam_questions(store, source, n, language):
    task = (f"Write {n} likely exam questions (mix of short and long) with a model answer for each. "
            "Use markdown: **Q1.** ... then the answer. Mention page numbers like (page 3).")
    return _ask(store, source, task, language, 3000)