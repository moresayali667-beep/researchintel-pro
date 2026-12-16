import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import load_testset, load_pages, norm, OUT_DIR
from src.chunker import chunk_documents
from src.vector_store import VectorStore

MODELS = ["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]
CHUNK_CONFIGS = [(400, 80), (800, 150), (1200, 200)]
K_VALUES = [1, 3, 5]


def is_relevant(chunk, question):
    if chunk["source"] != question["source"]:
        return False
    chunk_text = norm(chunk["text"])
    return any(norm(evidence) in chunk_text for evidence in question["evidence"])


def run_config(model_name, chunk_size, overlap, pages, testset):
    chunks = []
    for page_list in pages.values():
        chunks.extend(chunk_documents(page_list, chunk_size, overlap))

    store = VectorStore(model_name)
    store.add(chunks)

    hits = {k: 0 for k in K_VALUES}
    reciprocal_rank_total = 0.0
    n_answerable = 0
    scores = []

    for question in testset:
        results = store.search(question["question"], k=max(K_VALUES))
        top1 = results[0]["score"] if results else 0.0
        scores.append((question["answerable"], top1))
        if not question["answerable"]:
            continue

        n_answerable += 1
        rank = next((i for i, result in enumerate(results, 1)
                     if is_relevant(result, question)), None)
        if rank:
            reciprocal_rank_total += 1.0 / rank
            for k in K_VALUES:
                if rank <= k:
                    hits[k] += 1

    row = {
        "model": model_name,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "n_chunks": len(chunks),
        "avg_chunk_len": int(sum(len(c["text"]) for c in chunks) / max(len(chunks), 1)),
    }
    for k in K_VALUES:
        row[f"Recall@{k}"] = hits[k] / n_answerable if n_answerable else 0.0
    row["MRR"] = reciprocal_rank_total / n_answerable if n_answerable else 0.0
    return row, scores


def threshold_sweep(scores):
    answerable_scores = [score for answerable, score in scores if answerable]
    unanswerable_scores = [score for answerable, score in scores if not answerable]
    rows = []
    for threshold in np.arange(0.10, 0.85, 0.05):
        threshold = round(float(threshold), 2)
        rows.append({
            "threshold": threshold,
            "answerable_passed": (
                sum(score >= threshold for score in answerable_scores) / len(answerable_scores)
                if answerable_scores else None
            ),
            "unanswerable_blocked": (
                sum(score < threshold for score in unanswerable_scores) / len(unanswerable_scores)
                if unanswerable_scores else None
            ),
        })
    return pd.DataFrame(rows)


def plot_recall(df):
    pivot = df.pivot(index="chunk_size", columns="model", values="Recall@5")
    ax = pivot.plot(kind="bar", figsize=(7, 4))
    ax.set_ylabel("Recall@5")
    ax.set_xlabel("Chunk size (characters)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Retrieval Recall@5: chunk size vs embedding model")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "recall_at_5.png"), dpi=150)
    plt.close()


def plot_threshold(sweep, label):
    plt.figure(figsize=(7, 4))
    plt.plot(sweep["threshold"], sweep["answerable_passed"], marker="o",
             label="Answerable questions passed")
    if sweep["unanswerable_blocked"].notna().any():
        plt.plot(sweep["threshold"], sweep["unanswerable_blocked"], marker="s",
                 label="Unanswerable questions blocked")
    plt.xlabel("min_score threshold")
    plt.ylabel("Fraction")
    plt.ylim(0, 1.05)
    plt.title(f"Threshold tuning ({label})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "threshold_tuning.png"), dpi=150)
    plt.close()


def main():
    testset = load_testset()
    pages = load_pages(testset)
    rows, all_scores = [], {}

    for model_name in MODELS:
        for chunk_size, overlap in CHUNK_CONFIGS:
            print(f"\n>> {model_name} | chunk={chunk_size} overlap={overlap}")
            start = time.time()
            row, scores = run_config(model_name, chunk_size, overlap, pages, testset)
            row["seconds"] = round(time.time() - start, 1)
            rows.append(row)
            all_scores[(model_name, chunk_size)] = scores
            print(f"Recall@5={row['Recall@5']:.3f} MRR={row['MRR']:.3f} chunks={row['n_chunks']}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "retrieval_results.csv"), index=False)
    print("\n===== RETRIEVAL RESULTS =====")
    print(df.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    best = df.sort_values(["Recall@5", "MRR"], ascending=False).iloc[0]
    best_model, best_chunk = best["model"], int(best["chunk_size"])
    print(f"\nBEST CONFIG: {best_model} | chunk_size={best_chunk} | "
          f"overlap={int(best['overlap'])} | Recall@5={best['Recall@5']:.3f}")

    plot_recall(df)
    sweep = threshold_sweep(all_scores[(best_model, best_chunk)])
    sweep.to_csv(os.path.join(OUT_DIR, "threshold_sweep.csv"), index=False)
    plot_threshold(sweep, f"{best_model}, chunk {best_chunk}")
    print("\n===== THRESHOLD SWEEP =====")
    print(sweep.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(f"\nSaved CSV files and charts in {OUT_DIR}/")


if __name__ == "__main__":
    main()
