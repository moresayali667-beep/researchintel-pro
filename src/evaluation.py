import random
from src.generator import generate
from src.rag import answer_question, NOT_FOUND, lang_name
from src.features import _parse_json

OUT_OF_SCOPE = ["What is the capital of France?",
                "Who won the FIFA World Cup in 2018?",
                "How do I bake a chocolate cake?"]

def generate_test_set(store, sources, n=10, question_language="English", seed=42):
    """Ask the AI to write one question per sampled chunk. The chunk's page is the 'right answer location'."""
    pool = [c for c in store.chunks if c["source"] in sources and len(c["text"]) >= 250]
    if not pool: raise ValueError("Not enough indexed text to build a test set.")
    picked = random.Random(seed).sample(pool, min(n, len(pool)))
    lang = lang_name(question_language)
    system = ("You write exam-style test questions from research text. Return ONLY valid JSON: "
              '{"items":[{"id":1,"question":"...","answer":"..."}]} with exactly one item per passage, '
              "in the same order. Each question must be answerable from that passage alone, specific, "
              f"and must not mention the word passage. Write every question in {lang}. "
              "Write every answer in English, in one or two sentences.")
    items = []
    for start in range(0, len(picked), 3):
        batch = picked[start:start + 3]
        context = "\n\n".join(f'[{i}] {c["text"]}' for i, c in enumerate(batch, 1))
        data = _parse_json(generate(context, system, 2000)) or {}
        got = {}
        for x in data.get("items", []):
            try: got[int(x.get("id"))] = x
            except Exception: continue
        for i, c in enumerate(batch, 1):
            x = got.get(i)
            if x and x.get("question") and x.get("answer"):
                items.append({"question": str(x["question"]), "reference": str(x["answer"]),
                              "source": c["source"], "page": c["page"]})
    if not items: raise ValueError("The AI could not write test questions. Please try again.")
    return items

def _rank(results, source, page):
    for i, r in enumerate(results, 1):
        if r["source"] == source and r["page"] == page: return i
    return None

def _judge(question, reference, result):
    if not result["found"]:
        return 0.0, None
    system = ('You are a strict grader. Return ONLY JSON: {"correctness":"correct|partial|incorrect",'
              '"faithful":true|false}. correctness: compare the model answer with the reference answer '
              "(ignore wording and language). faithful: true only if every factual claim in the model "
              "answer is supported by the passages.")
    passages = "\n\n".join(f'[{i}] {s["text"]}' for i, s in enumerate(result["sources"], 1))
    prompt = (f"Question: {question}\nReference answer: {reference}\n"
              f"Model answer: {result['answer']}\n\nPassages:\n{passages}")
    data = _parse_json(generate(prompt, system, 500)) or {}
    score = {"correct": 1.0, "partial": 0.5}.get(str(data.get("correctness", "")).lower().strip(), 0.0)
    faithful = data.get("faithful")
    return score, (bool(faithful) if isinstance(faithful, bool) else None)

def run_evaluation(store, items, k=6, threshold=0.2, judge=False, language="English", progress=None):
    total = len(items) + (len(OUT_OF_SCOPE) if judge else 0)
    done, rows, oos = 0, [], []
    for it in items:
        row = {"question": it["question"], "source": it["source"], "page": it["page"],
               "dense_rank": _rank(store.search(it["question"], k=10, hybrid=False), it["source"], it["page"]),
               "hybrid_rank": _rank(store.search(it["question"], k=10, hybrid=True), it["source"], it["page"])}
        if judge:
            result = answer_question(store, it["question"], k, threshold, language)
            score, faithful = _judge(it["question"], it["reference"], result)
            row.update({"correctness": score, "faithful": faithful, "answer": result["answer"]})
        rows.append(row)
        done += 1
        if progress: progress(done, total)
    if judge:
        for q in OUT_OF_SCOPE:
            result = answer_question(store, q, k, threshold, "English")
            refused = (not result["found"]) or NOT_FOUND["English"].lower().rstrip(".") in result["answer"].lower()
            oos.append({"question": q, "refused": refused})
            done += 1
            if progress: progress(done, total)
    return rows, oos

def summarize(rows, oos):
    n = len(rows)
    if n == 0: return {}
    def hit(key, kk): return sum(1 for r in rows if r[key] and r[key] <= kk) / n
    def mrr(key): return sum(1 / r[key] for r in rows if r[key]) / n
    s = {"questions": n,
         "dense_hit1": hit("dense_rank", 1), "dense_hit5": hit("dense_rank", 5), "dense_mrr": mrr("dense_rank"),
         "hybrid_hit1": hit("hybrid_rank", 1), "hybrid_hit5": hit("hybrid_rank", 5), "hybrid_mrr": mrr("hybrid_rank")}
    judged = [r for r in rows if "correctness" in r]
    if judged:
        s["answer_correctness"] = sum(r["correctness"] for r in judged) / len(judged)
        faith = [r["faithful"] for r in judged if r["faithful"] is not None]
        if faith: s["faithfulness"] = sum(1 for f in faith if f) / len(faith)
    if oos:
        s["refusal_rate"] = sum(1 for o in oos if o["refused"]) / len(oos)
    return s