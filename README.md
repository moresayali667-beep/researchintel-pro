---
title: ResearchIntel Pro
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# ResearchIntel Pro

AI-powered literature analysis using RAG and NLP.

Upload PDF, DOCX, and image files; ask questions with source/page references; generate paper summaries; compare papers; and search arXiv.

## Run locally

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env
streamlit run app/app.py
```

Set an LLM provider and its API key in `.env`. Never commit `.env`.

FastAPI: `uvicorn api.main:app --reload --port 8000` then open `http://localhost:8000/docs`.

## Project structure

- `app/`: Streamlit interface
- `api/`: FastAPI endpoints
- `src/`: ingestion, chunking, vector store, RAG, summaries, comparisons, arXiv
- `evaluation/`: evaluation scripts and results (to be completed from supplied Step 8)

## Important

Evaluation metrics are intentionally not filled in until real evaluation is run. The default vector embedding model is `all-MiniLM-L6-v2`.
