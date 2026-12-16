import re
from src.generator import generate

LANGUAGES = ["English", "मराठी", "हिन्दी"]
LANG_NAMES = {"English": "English", "मराठी": "Marathi", "हिन्दी": "Hindi"}
NOT_FOUND = {
    "English": "I could not find this in the uploaded documents.",
    "मराठी": "अपलोड केलेल्या कागदपत्रांमध्ये मला हे सापडले नाही.",
    "हिन्दी": "मुझे अपलोड किए गए दस्तावेज़ों में यह नहीं मिला।",
}

# Marathi and Hindi share the Devanagari script, so a few common words help tell them apart.
_MARATHI = {"आहे", "आहेत", "काय", "म्हणजे", "आणि", "नाही", "होते", "कसे", "कोण", "किती", "मध्ये",
            "साठी", "माझ्या", "करा", "सांगा", "मला", "त्याचे", "याचा", "असते", "होतो"}
_HINDI = {"है", "हैं", "क्या", "और", "नहीं", "में", "की", "के", "को", "से", "कैसे", "कौन", "कितना",
          "मुझे", "बताओ", "बताइए", "करें", "था", "थी", "यह", "वह", "लिए", "होता"}

def detect_language(text):
    if not re.search(r"[\u0900-\u097F]", text or ""):
        return "English"
    words = re.findall(r"[\u0900-\u097F]+", text)
    marathi = sum(w in _MARATHI for w in words)
    hindi = sum(w in _HINDI for w in words)
    return "हिन्दी" if hindi > marathi else "मराठी"

def resolve_language(language, text=""):
    """'Auto' follows the language of the question (English, Marathi or Hindi)."""
    return detect_language(text) if language == "Auto" else language

def lang_name(language):
    return LANG_NAMES.get(language, "English")

def system_prompt(language):
    return (f"You are a research-paper assistant. Answer ONLY using the supplied passages. "
            f"The question may be written in any language and the passages are usually in English. "
            f"Write the answer in {lang_name(language)}; keep technical terms in English where natural. "
            f"Cite every factual claim with passage numbers like [1]. If the passages do not contain "
            f"the answer, reply exactly: {NOT_FOUND.get(language, NOT_FOUND['English'])} "
            f"Do not invent citations or facts.")

def build_context(results):
    return "\n\n".join(f'[{i}] Source: {r["source"]}, page: {r["page"]}\n{r["text"]}'
                       for i, r in enumerate(results, 1))

def standalone_question(history, question):
    """Turn a short follow-up such as 'explain more' into a full question using the last few messages."""
    recent = [m for m in history if m.get("role") in ("user", "assistant")][-4:]
    if not recent or len(question.split()) > 8:
        return question
    convo = "\n".join(f'{m["role"]}: {str(m["content"])[:300]}' for m in recent)
    system = ("Rewrite the user's last message as ONE complete standalone question, in the same language as "
              "that message, using the conversation for context. If it is already complete, return it "
              "unchanged. Output only the question.")
    out = generate(f"Conversation:\n{convo}\n\nLast message: {question}", system, 200).strip()
    return out.splitlines()[0].strip() if out else question

def answer_question(store, question, k=5, min_score=0.2, language="English"):
    nf = NOT_FOUND.get(language, NOT_FOUND["English"])
    results = [r for r in store.search(question, k=k) if r["score"] >= min_score]
    if not results:
        return {"answer": nf, "sources": [], "citations": [], "found": False}
    answer = generate(f"Question: {question}\n\nPassages:\n{build_context(results)}",
                      system_prompt(language), max_tokens=1000)
    sources = [{"source": r["source"], "page": r["page"], "score": round(r["score"], 4),
                "text": r["text"]} for r in results]
    citations = [f'[{i}] {r["source"]}, page {r["page"]}' for i, r in enumerate(results, 1)]
    return {"answer": answer, "sources": sources, "citations": citations, "found": True}

def load_or_build_store():
    from src.vector_store import VectorStore
    import os
    if os.path.exists("data/index/faiss.index") and os.path.exists("data/index/chunks.json"):
        return VectorStore.load("data/index")
    return VectorStore()