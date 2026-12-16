import json, os, re, math, threading
from collections import Counter
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

def _tokens(text):
    return re.findall(r"\w+", text.lower())

_MODELS = {}                 # the AI search model is loaded once and shared by all visitors
_LOCK = threading.Lock()

def _get_model(name):
    with _LOCK:
        if name not in _MODELS:
            m = SentenceTransformer(name)
            m.max_seq_length = 256
            _MODELS[name] = m
        return _MODELS[name]

class VectorStore:
    def __init__(self, model_name=DEFAULT_MODEL):
        self.model_name = model_name
        self.model = _get_model(model_name)
        self.index = faiss.IndexFlatIP(self.model.get_sentence_embedding_dimension())
        self.chunks = []
        self._tokset, self._len = [], []

    def _encode(self, texts):
        with _LOCK:
            return self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True,
                                     show_progress_bar=False)

    def _index_tokens(self, chunks):
        for c in chunks:
            toks = _tokens(c["text"])
            self._tokset.append(set(toks))
            self._len.append(len(toks))

    def add(self, chunks):
        if not chunks: return
        vectors = self._encode([c["text"] for c in chunks])
        self.index.add(np.asarray(vectors, dtype="float32"))
        self.chunks.extend(chunks)
        self._index_tokens(chunks)

    def _keyword_scores(self, query, idxs, k1=1.5, b=0.75):
        qt = set(_tokens(query))
        if not qt or not self.chunks: return {}
        n = len(self.chunks)
        avgdl = (sum(self._len) / n) or 1
        df = {t: sum(1 for s in self._tokset if t in s) for t in qt}
        scores = {}
        for i in idxs:
            toks = _tokens(self.chunks[i]["text"])
            tf, dl, s = Counter(toks), (len(toks) or 1), 0.0
            for t in qt:
                f = tf.get(t, 0)
                if f:
                    idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                    s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
            scores[i] = s
        return scores

    def search(self, query, k=5, hybrid=True):
        """hybrid=True: meaning (embeddings) + keywords (BM25) fused by rank. hybrid=False: plain embedding search."""
        if self.index.ntotal == 0: return []
        if not hybrid:
            q = self._encode([query])
            scores, ids = self.index.search(np.asarray(q, dtype="float32"), min(k, self.index.ntotal))
            return [{"score": float(s), **self.chunks[int(i)]} for s, i in zip(scores[0], ids[0]) if i >= 0]
        pool = min(max(k * 4, 30), self.index.ntotal)
        q = self._encode([query])
        scores, ids = self.index.search(np.asarray(q, dtype="float32"), pool)
        cands = [(float(s), int(i)) for s, i in zip(scores[0], ids[0]) if i >= 0]
        kw = self._keyword_scores(query, [i for _, i in cands])
        kw_order = [i for i in sorted(kw, key=kw.get, reverse=True) if kw[i] > 0]
        kw_rank = {i: r for r, i in enumerate(kw_order)}
        fused = {}
        for r, (_, i) in enumerate(cands):
            fused[i] = 1 / (60 + r) + (1 / (60 + kw_rank[i]) if i in kw_rank else 0)
        best = sorted(cands, key=lambda c: fused[c[1]], reverse=True)[:k]
        return [{"score": s, **self.chunks[i]} for s, i in best]

    def save(self, folder="data/index"):
        os.makedirs(folder, exist_ok=True)
        faiss.write_index(self.index, os.path.join(folder, "faiss.index"))
        with open(os.path.join(folder, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump({"model_name": self.model_name, "chunks": self.chunks}, f, ensure_ascii=False)

    @classmethod
    def load(cls, folder="data/index"):
        with open(os.path.join(folder, "chunks.json"), encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("model_name") != DEFAULT_MODEL:
            return cls()  # old index used a different model: start fresh
        obj = cls()
        obj.index = faiss.read_index(os.path.join(folder, "faiss.index"))
        obj.chunks = payload["chunks"]
        obj._index_tokens(obj.chunks)
        return obj