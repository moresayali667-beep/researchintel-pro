import re

def split_into_sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]

def chunk_text(text, chunk_size=800, overlap=150):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    sentences = split_into_sentences(text)
    if not sentences:
        sentences = [text.strip()] if text.strip() else []
    chunks, current = [], ""
    for sentence in sentences:
        # Split exceptionally long sentences so chunks remain bounded.
        pieces = [sentence[i:i+chunk_size] for i in range(0, len(sentence), chunk_size)] if len(sentence) > chunk_size else [sentence]
        for piece in pieces:
            candidate = (current + " " + piece).strip()
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                tail = current[-overlap:] if overlap and current else ""
                current = (tail + " " + piece).strip()
                if len(current) > chunk_size:
                    current = current[-chunk_size:]
    if current:
        chunks.append(current)
    return chunks

def chunk_documents(pages, chunk_size=800, overlap=150):
    out = []
    for page in pages:
        for i, chunk in enumerate(chunk_text(page["text"], chunk_size, overlap)):
            out.append({"chunk_id": f'{page["source"]}_p{page["page"]}_c{i}',
                        "text": chunk, "source": page["source"], "page": page["page"]})
    return out
