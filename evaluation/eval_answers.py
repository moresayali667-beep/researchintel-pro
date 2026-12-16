import os
import re
import time
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import load_testset, load_pages, OUT_DIR
from src.chunker import chunk_documents
from src.vector_store import VectorStore
from src.rag import answer_question
from src.generator import generate, PROVIDER, MODEL

MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 800
OVERLAP = 150
K = 5
MIN_SCORE = 0.25

JUDGE_SYSTEM = """You are a strict evaluator of a question answering system.
You receive a QUESTION, REFERENCE answer, SYSTEM ANSWER, and CONTEXT passages.
Decide:
1. ACCURACY: correct if meaning and key facts match; partial if some key facts are right;
   incorrect otherwise.
2. GROUNDED: yes if every factual claim is supported by CONTEXT; no if any claim is unsupported.
Reply exactly:
ACCURACY: <correct|partial|incorrect>
GROUNDED: <yes|no>"""


def judge(question, reference, answer, sources):
    context = "\n\n".join(
        f'[{i}] {source.get("text", "")}' for i, source in enumerate(sources, 1)
    )
    prompt = (
        f"QUESTION:\n{question}\n\nREFERENCE ANSWER:\n{reference}\n\n"
        f"SYSTEM ANSWER:\n{answer}\n\nCONTEXT:\n{context}"
    )
    output = generate(prompt, JUDGE_SYSTEM, max_tokens=50)
    accuracy = re.search(r"ACCURACY:\s*(correct|partial|incorrect)", output, re.I)
    grounded = re.search(r"GROUNDED:\s*(yes|no)", output, re.I)
    return (
        accuracy.group(1).lower() if accuracy else "unparsed",
        grounded.group(1).lower() if grounded else "unparsed",
    )


def pct(numerator, denominator):
    return round(100 * numerator / denominator, 1) if denominator else 0.0


def main():
    testset = load_testset()
    pages = load_pages(testset)
    chunks = []
    for page_list in pages.values():
        chunks.extend(chunk_documents(page_list, CHUNK_SIZE, OVERLAP))

    store = VectorStore(MODEL_NAME)
    store.add(chunks)
    print(f"\nIndex ready: {len(chunks)} chunks | LLM: {PROVIDER}/{MODEL}\n")

    rows = []
    for i, question in enumerate(testset, 1):
        print(f"[{i}/{len(testset)}] {question['question'][:70]}")
        row = {
            "question": question["question"],
            "answerable": question["answerable"],
            "answer": "",
            "refused": False,
            "accuracy": "",
            "grounded": "n/a",
            "latency_sec": 0.0,
        }
        try:
            start = time.time()
            result = answer_question(store, question["question"], k=K, min_score=MIN_SCORE)
            row["latency_sec"] = round(time.time() - start, 2)
            row["answer"] = result["answer"]
            row["refused"] = (
                not result["found"]
                or "could not find" in result["answer"].lower()
            )

            if question["answerable"]:
                if row["refused"]:
                    row["accuracy"] = "incorrect"
                else:
                    row["accuracy"], row["grounded"] = judge(
                        question["question"], question["reference"],
                        result["answer"], result["sources"]
                    )
        except Exception as error:
            print("   error:", error)
            row["answer"] = f"ERROR: {error}"
            row["accuracy"] = "error" if question["answerable"] else ""
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "answer_results.csv"),
              index=False, encoding="utf-8-sig")

    answerable = df[df["answerable"]]
    unanswerable = df[~df["answerable"]]
    judged = answerable[answerable["grounded"].isin(["yes", "no"])]

    correct = int((answerable["accuracy"] == "correct").sum())
    partial = int((answerable["accuracy"] == "partial").sum())
    ungrounded = int((judged["grounded"] == "no").sum())
    refused_correctly = int(unanswerable["refused"].sum())

    summary = {
        "Answerable questions": len(answerable),
        "Answer accuracy % (strict)": pct(correct, len(answerable)),
        "Answer accuracy % (lenient; partial = 0.5)": pct(correct + 0.5 * partial, len(answerable)),
        "Hallucination rate % (ungrounded judged answers)": pct(ungrounded, len(judged)),
        "Unanswerable questions": len(unanswerable),
        "Correct refusal rate %": pct(refused_correctly, len(unanswerable)),
        "Average latency (sec)": round(float(df["latency_sec"].mean()), 2),
    }

    print("\n===== ANSWER EVALUATION SUMMARY =====")
    for metric, value in summary.items():
        print(f"{metric:<48} {value}")

    pd.DataFrame(list(summary.items()), columns=["metric", "value"]).to_csv(
        os.path.join(OUT_DIR, "answer_summary.csv"), index=False
    )

    labels = ["Accuracy\n(strict)", "Accuracy\n(lenient)",
              "Hallucination\nrate", "Correct\nrefusal"]
    values = [
        summary["Answer accuracy % (strict)"],
        summary["Answer accuracy % (lenient; partial = 0.5)"],
        summary["Hallucination rate % (ungrounded judged answers)"],
        summary["Correct refusal rate %"],
    ]
    plt.figure(figsize=(7, 4))
    bars = plt.bar(labels, values)
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 1,
                 f"{value}%", ha="center")
    plt.ylim(0, 110)
    plt.ylabel("Percent")
    plt.title("ResearchIntel Pro: end-to-end evaluation")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "answer_metrics.png"), dpi=150)
    plt.close()
    print(f"\nSaved results in {OUT_DIR}/")


if __name__ == "__main__":
    main()
