from src.generator import generate
from src.rag import lang_name

def literature_review(store, topic, sources, language="English", per_paper=3):
    hits = store.search(topic, k=min(len(store.chunks), 400))
    groups = {}
    for h in hits:
        if h["source"] in sources:
            groups.setdefault(h["source"], []).append(h)
    if not groups:
        raise ValueError("निवडलेल्या papers मध्ये या topic शी संबंधित मजकूर सापडला नाही.")
    lines, refs = [], []
    for n, (src, items) in enumerate(groups.items(), 1):
        refs.append(f"[{n}] {src}")
        for r in items[:per_paper]:
            lines.append(f'[{n}] (page {r["page"]}) {r["text"][:500]}')
    system = ("You write a short literature review from the given passages only. "
              "Write 3 to 5 paragraphs: what each paper contributes, where they agree or differ, "
              "and one closing sentence on what is still missing. "
              "Cite every statement with the paper number like [1] or [2][3]. "
              "Do not use outside knowledge. "
              f"Write in {lang_name(language)}.")
    text = generate(f"Topic: {topic}\n\nPassages:\n" + "\n".join(lines), system, 3000)
    return {"review": text, "references": refs}