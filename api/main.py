import os, sys, shutil, threading
from pathlib import Path
from typing import List
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from src.file_reader import read_file
from src.chunker import chunk_documents
from src.vector_store import VectorStore
from src.rag import answer_question
from src.features import summarize_document, compare_documents
from src.arxiv_fetch import search_arxiv, download_pdf, pdf_filename
from src.generator import PROVIDER, MODEL

UPLOAD_DIR, INDEX_DIR = "data/uploads", "data/index"
ALLOWED_EXT = {".pdf",".docx",".png",".jpg",".jpeg"}
os.makedirs(UPLOAD_DIR, exist_ok=True)
app = FastAPI(title="ResearchIntel Pro API", version="1.0",
              description="RAG research assistant API")
lock = threading.Lock()

def load_store():
    if os.path.exists(f"{INDEX_DIR}/faiss.index") and os.path.exists(f"{INDEX_DIR}/chunks.json"):
        return VectorStore.load(INDEX_DIR)
    return VectorStore()
store = load_store()

def indexed_files():
    return sorted({c["source"] for c in store.chunks})

def index_path(path):
    chunks = chunk_documents(read_file(path))
    if not chunks: return 0
    with lock:
        store.add(chunks); store.save(INDEX_DIR)
    return len(chunks)

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    k: int = Field(5, ge=1, le=20)
    min_score: float = Field(0.25, ge=0, le=1)
class SummaryRequest(BaseModel): source: str
class CompareRequest(BaseModel): sources: List[str] = Field(..., min_length=2, max_length=4)
class ArxivAddRequest(BaseModel):
    arxiv_id: str
    title: str
    pdf_url: str

@app.get("/health")
def health():
    return {"status":"ok","llm_provider":PROVIDER,"llm_model":MODEL,
            "files":len(indexed_files()),"chunks":int(store.index.ntotal)}
@app.get("/files")
def list_files(): return {"files":indexed_files()}
@app.post("/upload")
def upload(files: List[UploadFile] = File(...)):
    results=[]
    for f in files:
        name=os.path.basename(f.filename or "")
        ext=Path(name).suffix.lower()
        if ext not in ALLOWED_EXT:
            results.append({"file":name,"status":"skipped","detail":"Unsupported type"}); continue
        if name in indexed_files():
            results.append({"file":name,"status":"skipped","detail":"Already indexed"}); continue
        try:
            path=os.path.join(UPLOAD_DIR,name)
            with open(path,"wb") as out: shutil.copyfileobj(f.file,out)
            n=index_path(path)
            results.append({"file":name,"status":"indexed" if n else "failed","chunks":n})
        except Exception as e: results.append({"file":name,"status":"failed","detail":str(e)})
    return {"results":results}
@app.post("/ask")
def ask(req: AskRequest):
    if store.index.ntotal==0: raise HTTPException(400,"No files indexed.")
    try: return answer_question(store,req.question,req.k,req.min_score)
    except Exception as e: raise HTTPException(500,str(e))
@app.post("/summary")
def summary(req: SummaryRequest):
    if req.source not in indexed_files(): raise HTTPException(404,"File not indexed.")
    try: return summarize_document(store,req.source)
    except Exception as e: raise HTTPException(500,str(e))
@app.post("/compare")
def compare(req: CompareRequest):
    missing=[s for s in req.sources if s not in indexed_files()]
    if missing: raise HTTPException(404,f"Files not indexed: {missing}")
    try: return compare_documents(store,req.sources)
    except Exception as e: raise HTTPException(500,str(e))
@app.get("/arxiv/search")
def arxiv_search(query: str, max_results: int=5):
    try: return {"results":search_arxiv(query,max(1,min(max_results,10)))}
    except Exception as e: raise HTTPException(502,str(e))
@app.post("/arxiv/add")
def arxiv_add(req: ArxivAddRequest):
    if not req.pdf_url.startswith("https://arxiv.org/"): raise HTTPException(400,"Only arxiv.org URLs allowed.")
    paper={"arxiv_id":req.arxiv_id,"title":req.title,"pdf_url":req.pdf_url}
    name=pdf_filename(paper)
    if name in indexed_files(): return {"file":name,"status":"skipped"}
    try:
        path=download_pdf(paper,UPLOAD_DIR); n=index_path(path)
        if not n: raise HTTPException(422,"No text extracted.")
        return {"file":name,"status":"indexed","chunks":n}
    except HTTPException: raise
    except Exception as e: raise HTTPException(502,str(e))
@app.delete("/clear")
def clear():
    global store
    with lock:
        shutil.rmtree(INDEX_DIR,ignore_errors=True)
        store=VectorStore()
    return {"status":"cleared"}
