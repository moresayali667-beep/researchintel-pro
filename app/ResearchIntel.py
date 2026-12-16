import os, sys, shutil, tempfile, json, io, time, uuid
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import streamlit as st
from pathlib import Path
from src.file_reader import read_file
from src.chunker import chunk_documents
from src.vector_store import VectorStore
from src.generator import set_api_key
from src.rag import answer_question, resolve_language, standalone_question, LANGUAGES
from src.verify import verify_answer
from src.features import (summarize_document, compare_documents, verify_claim,
                          find_research_gaps, reliability_check)
from src.arxiv_fetch import search_arxiv, download_pdf
from src.research import bibtex
from study_ui import render_study
from eval_ui import render_eval
from doi_ui import render_doi
from research_ui import render_claim_table, render_novelty, render_lit_review

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
INDEX_DIR = "data/index"
CHATS_FILE = "data/chats.json"
NOTES_FILE = "data/notes.json"
CHUNK_SIZE, OVERLAP = 600, 120
SUBTITLE = ("Evidence-First, Cross-Lingual RAG for Verifiable Literature Analysis, "
            "Claim Checking and Novelty Assessment")
TAGLINE = "*Don't just ask your papers. Verify them.*"

st.set_page_config(page_title="ResearchIntel Pro", page_icon="📚", layout="wide",
                   initial_sidebar_state="expanded")

# ---------- look and feel (safe to delete this block; the app still works) ----------
st.markdown("""<style>
:root { --ri-accent: #0f9d8a; --ri-accent-soft: rgba(15,157,138,0.16); }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.4rem; max-width: 1100px; }

/* sidebar: vertical app menu */
section[data-testid="stSidebar"] { min-width: 250px; max-width: 270px; }
section[data-testid="stSidebar"] div[role="radiogroup"] { flex-direction: column; gap: 0.2rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    width: 100%; margin: 0; padding: 0.55rem 0.85rem; border-radius: 12px;
    border: none; background: transparent; cursor: pointer; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background: rgba(128,128,128,0.14); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: var(--ri-accent-soft); font-weight: 600; }
section[data-testid="stSidebar"] .stButton > button { border-radius: 12px; text-align: left; }

/* tool tabs in the main area: pills */
div[data-testid="stMain"] div[role="radiogroup"], .main div[role="radiogroup"] { gap: 0.4rem; flex-wrap: wrap; }
div[data-testid="stMain"] div[role="radiogroup"] > label, .main div[role="radiogroup"] > label {
    background: rgba(128,128,128,0.12); border: 1px solid rgba(128,128,128,0.30);
    border-radius: 999px; padding: 0.15rem 0.9rem; margin: 0; }
div[data-testid="stMain"] div[role="radiogroup"] > label > div:first-child,
.main div[role="radiogroup"] > label > div:first-child { display: none; }
div[data-testid="stMain"] div[role="radiogroup"] > label:has(input:checked),
.main div[role="radiogroup"] > label:has(input:checked) {
    background: var(--ri-accent-soft); border-color: var(--ri-accent); }

/* chat */
div[data-testid="stChatMessage"] { border-radius: 16px; padding: 0.8rem 1rem; }
.ri-hero { padding: 2.2rem 0 0.6rem 0; }
.ri-hero h2 { margin: 0 0 0.3rem 0; }
</style>""", unsafe_allow_html=True)

def _flag(name):
    value = os.getenv(name)
    if value is None:
        try: value = st.secrets.get(name)
        except Exception: value = None
    return str(value).strip().lower() in {"1", "true", "yes"}

# PUBLIC_MODE=1 (online): every visitor uses their own Gemini key and a private in-memory library.
# Otherwise (your laptop): the key comes from .env and the library, chats and notes are saved on disk.
PUBLIC = _flag("PUBLIC_MODE")

password = os.getenv("APP_PASSWORD")
if password and not st.session_state.get("authed"):
    pw = st.text_input("App password", type="password")
    if pw and pw == password:
        st.session_state.authed = True; st.rerun()
    elif pw: st.error("Incorrect password.")
    st.stop()

if PUBLIC and not os.getenv("GEMINI_API_KEY"):
    if not st.session_state.get("user_key"):
        st.title("📚 ResearchIntel Pro")
        st.caption(SUBTITLE)
        st.markdown(TAGLINE)
        st.subheader("🔑 Start with your own free Gemini key")
        st.markdown(
            "**How to get it (free, no card):** open **aistudio.google.com**, sign in with Google, click "
            "**Get API key** → **Create API key**, copy it and paste it below.  \n"
            "**कशी मिळवायची (मराठी):** aistudio.google.com उघडा → Google ने login करा → **Get API key** → "
            "**Create API key** → key copy करून खाली paste करा.  \n"
            "**कैसे पाएँ (हिन्दी):** aistudio.google.com खोलें → Google से login करें → **Get API key** → "
            "**Create API key** → key कॉपी करके नीचे paste करें.  \n\n"
            "Your key and papers stay only in this visit. The text is sent to Google's Gemini to answer, so please "
            "do not upload confidential documents. / गोपनीय कागदपत्रे upload करू नका. / गोपनीय दस्तावेज़ अपलोड न करें.")
        entered = st.text_input("Gemini API key", type="password", key="key_box")
        if st.button("Start", disabled=not entered.strip()):
            st.session_state.user_key = entered.strip()
            st.rerun()
        st.stop()
    set_api_key(st.session_state.user_key)

@st.cache_resource
def get_store():
    if os.path.exists(f"{INDEX_DIR}/faiss.index") and os.path.exists(f"{INDEX_DIR}/chunks.json"):
        return VectorStore.load(INDEX_DIR)
    return VectorStore()

if "store" not in st.session_state:
    with st.spinner("Loading AI search model (first time can take a few minutes)..."):
        st.session_state.store = VectorStore() if PUBLIC else get_store()
if "work_dir" not in st.session_state:
    st.session_state.work_dir = tempfile.mkdtemp(prefix="ri_") if PUBLIC else "data/uploads"
    os.makedirs(st.session_state.work_dir, exist_ok=True)
UPLOAD_DIR = st.session_state.work_dir
store = st.session_state.store

def index_file(path):
    """Read, split and index one file. Online, the file is deleted right after reading."""
    chunks = chunk_documents(read_file(path), CHUNK_SIZE, OVERLAP)
    if chunks:
        store.add(chunks)
        if not PUBLIC: store.save(INDEX_DIR)
    if PUBLIC:
        try: os.remove(path)
        except OSError: pass
    return len(chunks)

# ---------- saved chats and notes ----------
def _load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f: return json.load(f)
    except Exception:
        return default

def _dump(path, data):
    if PUBLIC: return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1,
                      default=lambda o: float(o) if hasattr(o, "__float__") else str(o))
    except Exception:
        pass

def save_chats():
    _dump(CHATS_FILE, {cid: c for cid, c in st.session_state.chats.items() if c["messages"]})

def save_notes():
    _dump(NOTES_FILE, st.session_state.notes)

def new_chat():
    cid = uuid.uuid4().hex[:8]
    st.session_state.chats[cid] = {"title": "New chat", "created": time.time(), "messages": []}
    st.session_state.current_chat = cid
    st.session_state.messages = st.session_state.chats[cid]["messages"]
    st.session_state.nav = "💬 Chat"

def open_chat(cid):
    st.session_state.current_chat = cid
    st.session_state.messages = st.session_state.chats[cid]["messages"]
    st.session_state.nav = "💬 Chat"

def delete_chat():
    st.session_state.chats.pop(st.session_state.current_chat, None)
    save_chats()
    new_chat()

def save_note(idx):
    msgs = st.session_state.messages
    answer = msgs[idx]
    question = msgs[idx - 1]["content"] if idx > 0 else ""
    st.session_state.notes.insert(0, {
        "id": uuid.uuid4().hex[:8], "time": time.strftime("%d %b %Y, %H:%M"),
        "question": question, "answer": answer["content"],
        "citations": (answer.get("result") or {}).get("citations", [])})
    save_notes()
    st.toast("⭐ Saved to Notes")

def delete_note(nid):
    st.session_state.notes = [n for n in st.session_state.notes if n["id"] != nid]
    save_notes()

if "chats" not in st.session_state:
    st.session_state.chats = {} if PUBLIC else _load_json(CHATS_FILE, {})
    st.session_state.notes = [] if PUBLIC else _load_json(NOTES_FILE, [])
    new_chat()
    st.session_state.nav = "💬 Chat"

# ---------- sidebar: app menu + recent chats ----------
NAV = ["💬 Chat", "📚 Library", "🎓 Study", "🧩 Tools", "⭐ Notes", "📊 Evaluate", "🔗 DOI Tools", "⚙️ Settings"]
files = sorted({c["source"] for c in store.chunks})

with st.sidebar:
    st.markdown("## 📚 ResearchIntel **Pro**")
    st.caption("Don't just ask your papers. Verify them.")
    st.button("➕  New chat", use_container_width=True, on_click=new_chat, type="primary")
    page = st.radio("Menu", NAV, label_visibility="collapsed", key="nav")
    st.divider()
    st.markdown("**Recent chats**")
    saved = [(cid, c) for cid, c in st.session_state.chats.items() if c["messages"]]
    saved.sort(key=lambda x: x[1]["created"], reverse=True)
    if not saved:
        st.caption("Your conversations will appear here.")
    for cid, c in saved[:8]:
        st.button(c["title"][:32] or "Chat", key=f"chat_{cid}", use_container_width=True,
                  on_click=open_chat, args=(cid,),
                  type="primary" if cid == st.session_state.current_chat else "secondary")
    st.divider()
    st.caption(f"📄 {len(files)} papers indexed  ·  🧩 {len(store.chunks)} passages")

# ---------- top bar ----------
top_l, top_r = st.columns([5, 1.6])
top_l.markdown(f"### {page}")
language = top_r.selectbox("Answer language", ["Auto"] + LANGUAGES, key="language",
                           help="Answer language. Auto follows the language of your question.")
ui_language = "English" if language == "Auto" else language

# settings are kept in session_state so they still apply on other pages
k = st.session_state.get("k", 6)
threshold = st.session_state.get("threshold", 0.2)
verify_on = st.session_state.get("verify_on", True)

# ---------- helpers ----------
def show_verification(v):
    if not v: return
    if v["verdict"] == "supported":
        st.success("✅ Verified: every statement is backed by the evidence passages")
    elif v["verdict"] == "partly":
        st.warning("⚠️ Partly verified. These statements were not found in the evidence:")
        for u in v["unsupported"]: st.write("•", u)
    elif v["verdict"] == "unsupported":
        st.error("❌ Not verified: the answer is not supported by the evidence")
    else:
        st.info("Could not double-check this answer.")

def show_sources(result):
    if result.get("rewritten"):
        st.caption(f'🔎 Understood your follow-up as: {result["rewritten"]}')
    show_verification(result.get("verification"))
    if result.get("citations"):
        st.caption("  \n".join(result["citations"]))
    if result.get("sources"):
        with st.expander("Evidence passages"):
            for i, s in enumerate(result["sources"], 1):
                st.markdown(f'**[{i}] {s["source"]}, page {s["page"]}** (score {s["score"]})')
                st.write(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))

VERDICT_LABEL = {
    "English": {"supports": "✅ Supported by your papers", "contradicts": "❌ Contradicted by your papers",
                "neutral": "➖ Neutral / unrelated", "insufficient": "❓ Not enough evidence",
                "unknown": "⚠️ Could not read the result"},
    "मराठी": {"supports": "✅ तुमचे papers याचं समर्थन करतात", "contradicts": "❌ तुमचे papers याच्या विरोधात आहेत",
              "neutral": "➖ तटस्थ / संबंध नाही", "insufficient": "❓ पुरेसा पुरावा नाही",
              "unknown": "⚠️ निकाल वाचता आला नाही"},
    "हिन्दी": {"supports": "✅ आपके papers इसका समर्थन करते हैं", "contradicts": "❌ आपके papers इसके विरोध में हैं",
              "neutral": "➖ तटस्थ / संबंध नहीं", "insufficient": "❓ पर्याप्त प्रमाण नहीं",
              "unknown": "⚠️ परिणाम पढ़ा नहीं जा सका"},
}
STANCE_ICON = {"supports": "✅", "contradicts": "❌", "neutral": "➖"}

def show_verdict(res, language):
    labels = VERDICT_LABEL.get(language, VERDICT_LABEL["English"])
    v = res["verdict"]
    box = {"supports": st.success, "contradicts": st.error, "neutral": st.info}.get(v, st.warning)
    box(labels.get(v, labels["unknown"]))
    st.progress(int(res["confidence"]))
    st.caption(f'Confidence: {res["confidence"]}%')
    st.markdown(res["explanation"])
    for e in res["evidence"]:
        with st.expander(f'{STANCE_ICON.get(e["stance"], "➖")} {e["source"]}, page {e["page"]}'):
            st.write(e["note"])
            st.caption(e["text"][:500])

def chat_markdown(messages, title="ResearchIntel Pro: chat export"):
    out = [f"# {title}", ""]
    for m in messages:
        if m["role"] == "user":
            out.append(f"**Q:** {m['content']}")
        else:
            out.append(f"**A:** {m['content']}")
            for c in (m.get("result") or {}).get("citations", []): out.append(f"- {c}")
        out.append("")
    return "\n".join(out)

def make_docx(title, blocks):
    """blocks = list of (heading, body, list_of_references). Returns bytes, or None if python-docx is missing."""
    try:
        from docx import Document
    except Exception:
        return None
    doc = Document()
    doc.add_heading(title, 0)
    for head, body, refs in blocks:
        doc.add_heading(head, level=2)
        doc.add_paragraph(body)
        for r in refs: doc.add_paragraph(r, style="List Bullet")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()

def chat_blocks(messages):
    blocks = []
    for i, m in enumerate(messages):
        if m["role"] == "assistant":
            q = messages[i - 1]["content"] if i > 0 else ""
            blocks.append((q[:120], m["content"], (m.get("result") or {}).get("citations", [])))
    return blocks

def start_with(text):
    st.session_state.pending_q = text

# ---------- pages ----------
if page == "💬 Chat":
    chat = st.session_state.chats[st.session_state.current_chat]
    messages = st.session_state.messages
    if not files:
        st.info("📚 Add papers first: open **Library**, upload a file and press *Index uploaded files*.")
    if not messages:
        st.markdown('<div class="ri-hero"><h2>What do you want to know from your papers?</h2></div>',
                    unsafe_allow_html=True)
        st.caption("Ask in English, मराठी or हिन्दी. Every answer shows the paper name and page number.")
        c1, c2, c3 = st.columns(3)
        c1.button("What is the main contribution of these papers?", on_click=start_with,
                  args=("What is the main contribution of these papers?",), use_container_width=True)
        c2.button("What datasets and metrics are used?", on_click=start_with,
                  args=("What datasets and metrics are used in these papers?",), use_container_width=True)
        c3.button("What limitations do the authors mention?", on_click=start_with,
                  args=("What limitations do the authors mention?",), use_container_width=True)
    else:
        with st.expander("⬇️ Export or delete this chat"):
            e1, e2, e3 = st.columns(3)
            e1.download_button("Markdown", chat_markdown(messages, chat["title"]).encode("utf-8"),
                               "chat.md", "text/markdown", use_container_width=True)
            docx_bytes = make_docx(chat["title"], chat_blocks(messages))
            if docx_bytes:
                e2.download_button("Word (.docx)", docx_bytes, "chat.docx",
                                   "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                   use_container_width=True)
            else:
                e2.caption("For Word export run: pip install python-docx")
            e3.button("🗑 Delete chat", on_click=delete_chat, use_container_width=True)
    for i, m in enumerate(messages):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                if m.get("result"): show_sources(m["result"])
                st.button("⭐ Save to notes", key=f"save_{st.session_state.current_chat}_{i}",
                          on_click=save_note, args=(i,))
    question = st.chat_input("Ask a question about your papers (English, मराठी or हिन्दी)...")
    if not question:
        question = st.session_state.pop("pending_q", None)
    if question:
        history = list(messages)
        if not messages: chat["title"] = question.strip()[:40]
        messages.append({"role": "user", "content": question})
        with st.chat_message("user"): st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching papers and generating cited answer..."):
                try:
                    try: search_q = standalone_question(history, question)
                    except Exception: search_q = question
                    result = answer_question(store, search_q, k, threshold, resolve_language(language, question))
                    if search_q != question: result["rewritten"] = search_q
                    if verify_on and result["found"]:
                        try: result["verification"] = verify_answer(result["answer"], result["sources"])
                        except Exception: result["verification"] = {"verdict": "unknown", "unsupported": []}
                    messages.append({"role": "assistant", "content": result["answer"], "result": result})
                    save_chats()
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

elif page == "📚 Library":
    m1, m2 = st.columns(2)
    m1.metric("Papers", len(files))
    m2.metric("Passages", len(store.chunks))
    tab_files, tab_arxiv = st.tabs(["📁 My papers", "🔎 Find on arXiv"])
    with tab_files:
        uploads = st.file_uploader("Upload papers or notes", type=["pdf", "docx", "png", "jpg", "jpeg", "txt"],
                                   accept_multiple_files=True)
        if st.button("Index uploaded files", disabled=not uploads, type="primary"):
            for f in uploads:
                name = Path(f.name).name
                if name in {c["source"] for c in store.chunks}:
                    st.info(f"{name}: already indexed"); continue
                path = os.path.join(UPLOAD_DIR, name)
                with open(path, "wb") as out: out.write(f.getbuffer())
                with st.spinner(f"Reading {name} (scanned pages use OCR)..."):
                    n = index_file(path)
                if n: st.success(f"{name}: {n} chunks indexed")
                else: st.warning(f"{name}: no text extracted")
        st.markdown("**Indexed papers**")
        current = sorted({c["source"] for c in store.chunks})
        if current:
            cols = st.columns(2)
            for i, name in enumerate(current):
                with cols[i % 2].container(border=True):
                    st.markdown(f"📄 **{name}**")
                    st.caption(f'{sum(1 for c in store.chunks if c["source"] == name)} passages')
        else:
            st.caption("Nothing indexed yet. Upload a file above.")
        if st.button("Clear library"):
            if not PUBLIC: shutil.rmtree(INDEX_DIR, ignore_errors=True)
            st.session_state.store = VectorStore()
            st.rerun()
    with tab_arxiv:
        query = st.text_input("Search arXiv (type a topic in English, e.g. IoT security)")
        count = st.number_input("Maximum results", 1, 10, 5)
        if st.button("Search", disabled=not query):
            try: st.session_state.arxiv_results = search_arxiv(query, int(count))
            except Exception as e: st.error(str(e))
        for p in st.session_state.get("arxiv_results", []):
            with st.container(border=True):
                st.markdown(f'**{p["title"]}**')
                st.caption(", ".join(p["authors"]))
                st.write(p["summary"])
                if st.button("Add to library", key=p["arxiv_id"]):
                    try:
                        with st.spinner("Downloading and indexing..."):
                            path = download_pdf(p, UPLOAD_DIR)
                            n = index_file(path)
                        st.success(f"Added {n} chunks.")
                    except Exception as e: st.error(str(e))
                with st.expander("BibTeX citation"):
                    st.code(bibtex(p), language="bibtex")

elif page == "🎓 Study":
    render_study(store, files, ui_language)

elif page == "🧩 Tools":
    tool = st.radio("Tools menu", ["Summary", "Compare", "Claim Check", "Novelty Check", "Research Gaps",
                                   "Reliability", "Literature Review"], horizontal=True,
                    label_visibility="collapsed")
    if tool == "Summary":
        if files:
            source = st.selectbox("Choose paper", files)
            if st.button("Generate summary"):
                with st.spinner("Summarizing..."):
                    try:
                        result = summarize_document(store, source, ui_language)
                        st.markdown(result["summary"])
                        with st.expander("Sources"): st.write(result["sources"])
                    except Exception as e: st.error(str(e))
        else: st.info("Upload and index papers first.")
    elif tool == "Compare":
        if len(files) >= 2:
            selected = st.multiselect("Choose 2–4 papers", files, max_selections=4)
            if st.button("Compare papers", disabled=len(selected) < 2):
                with st.spinner("Comparing papers..."):
                    try: st.markdown(compare_documents(store, selected, ui_language)["comparison"])
                    except Exception as e: st.error(str(e))
        else: st.info("Index at least two papers.")
    elif tool == "Claim Check":
        st.subheader("Claim verification")
        view = st.radio("View", ["Paper-wise table", "Overall verdict"], horizontal=True)
        if view == "Paper-wise table":
            render_claim_table(store, files, ui_language, threshold)
        else:
            st.caption("Type a statement. The app checks whether your papers support or contradict it.")
            claim = st.text_area("Claim", placeholder="e.g. MQTT is a lightweight protocol suitable for IoT.")
            if not files: st.info("Upload and index papers first.")
            if st.button("Verify claim", disabled=not (claim.strip() and files)):
                with st.spinner("Checking the evidence..."):
                    try: show_verdict(verify_claim(store, claim.strip(), ui_language, max(k, 6), threshold), ui_language)
                    except Exception as e: st.error(str(e))
    elif tool == "Novelty Check":
        render_novelty(store, ui_language)
    elif tool == "Research Gaps":
        st.subheader("Research gap finder")
        st.caption("Finds common themes, limitations and what is still missing across your papers.")
        selected = st.multiselect("Choose papers", files, default=files[:4], max_selections=6)
        if not files: st.info("Upload and index papers first.")
        if st.button("Find research gaps", disabled=not selected):
            with st.spinner("Analysing papers..."):
                try: st.markdown(find_research_gaps(store, selected, ui_language)["report"])
                except Exception as e: st.error(str(e))
    elif tool == "Reliability":
        st.subheader("Reliability check")
        st.caption("Checks dataset size, baselines, metrics, reproducibility and limitations of a paper.")
        if files:
            source = st.selectbox("Choose paper", files)
            if st.button("Check reliability"):
                with st.spinner("Evaluating..."):
                    try: st.markdown(reliability_check(store, source, ui_language)["report"])
                    except Exception as e: st.error(str(e))
        else: st.info("Upload and index papers first.")
    else:
        render_lit_review(store, files, ui_language)

elif page == "⭐ Notes":
    notes = st.session_state.notes
    if not notes:
        st.info("No notes yet. In **Chat**, press *⭐ Save to notes* under any answer you want to keep.")
    else:
        st.caption(f"{len(notes)} saved answers")
        md = ["# ResearchIntel Pro: my notes", ""]
        for n in notes:
            md += [f"## {n['question']}", n["answer"], ""] + [f"- {c}" for c in n["citations"]] + [""]
        d1, d2 = st.columns(2)
        d1.download_button("Download notes (Markdown)", "\n".join(md).encode("utf-8"), "notes.md",
                           "text/markdown", use_container_width=True)
        docx_bytes = make_docx("My notes", [(n["question"][:120], n["answer"], n["citations"]) for n in notes])
        if docx_bytes:
            d2.download_button("Download notes (Word)", docx_bytes, "notes.docx",
                               "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                               use_container_width=True)
        for n in notes:
            with st.container(border=True):
                st.markdown(f"**{n['question'] or 'Saved answer'}**")
                st.caption(n["time"])
                st.markdown(n["answer"])
                if n["citations"]:
                    st.caption("  \n".join(n["citations"]))
                st.button("🗑 Delete", key=f"del_{n['id']}", on_click=delete_note, args=(n["id"],))

elif page == "📊 Evaluate":
    render_eval(store, files, k, threshold)

elif page == "🔗 DOI Tools":
    render_doi(index_file, UPLOAD_DIR)

else:
    st.markdown("**Answers**")
    st.session_state.verify_on = st.toggle("Double-check answers against the evidence (1 extra AI call)",
                                           value=verify_on)
    st.session_state.k = st.slider("Top-K: how many passages to read for each question", 1, 20, k)
    st.session_state.threshold = st.slider("Minimum similarity: how closely a passage must match", 0.0, 1.0,
                                           threshold, 0.05)
    st.caption("Tip: if the app says 'not found' too often, lower the similarity. If answers look unrelated, raise it.")
    st.divider()
    st.markdown("**Data**")
    s1, s2 = st.columns(2)
    if s1.button("Clear this chat", use_container_width=True):
        st.session_state.messages.clear()
        save_chats()
        st.rerun()
    if s2.button("Delete all chat history", use_container_width=True):
        st.session_state.chats = {}
        save_chats()
        new_chat()
        st.rerun()
    if PUBLIC and not os.getenv("GEMINI_API_KEY"):
        st.divider()
        st.caption("You are using your own Gemini key. Your papers stay only in this visit.")
        if st.button("Change API key"):
            st.session_state.user_key = ""
            st.rerun()
    st.divider()
    st.caption(SUBTITLE)
