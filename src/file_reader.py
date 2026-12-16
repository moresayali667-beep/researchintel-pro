import os
from pathlib import Path
import fitz
from docx import Document
from PIL import Image
import pytesseract

SUPPORTED = {".pdf", ".docx", ".png", ".jpg", ".jpeg"}

def read_pdf(path):
    out = []
    with fitz.open(path) as pdf:
        for i, page in enumerate(pdf, 1):
            text = page.get_text("text").strip()
            if len(text) < 20:
                try:
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                    import io
                    text = pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))))
                except Exception:
                    pass
            if text.strip():
                out.append({"text": text, "source": Path(path).name, "page": i})
    return out

def read_docx(path):
    doc = Document(path)
    blocks = []
    for p in doc.paragraphs:
        if p.text.strip():
            blocks.append(p.text.strip())
    for table in doc.tables:
        for row in table.rows:
            blocks.append(" | ".join(c.text.strip() for c in row.cells))
    text = "\n".join(blocks)
    return [{"text": text[i:i+5000], "source": Path(path).name, "page": (i//5000)+1}
            for i in range(0, len(text), 5000)]

def read_image(path):
    text = pytesseract.image_to_string(Image.open(path))
    return [{"text": text, "source": Path(path).name, "page": 1}] if text.strip() else []

def read_file(path):
    ext = Path(path).suffix.lower()
    if ext == ".pdf": return read_pdf(path)
    if ext == ".docx": return read_docx(path)
    if ext in {".png", ".jpg", ".jpeg"}: return read_image(path)
    raise ValueError(f"Unsupported file type: {ext}")
