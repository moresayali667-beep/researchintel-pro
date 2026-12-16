import pandas as pd
import streamlit as st
from src.research import claim_table, novelty_check, literature_review

STANCE_LABEL = {
    "English": {"supports": "✅ Agrees", "contradicts": "❌ Disagrees", "mixed": "⚖️ Mixed",
                "not_mentioned": "➖ Not mentioned", "unclear": "⚠️ Unclear"},
    "मराठी": {"supports": "✅ सहमत", "contradicts": "❌ विरोधात", "mixed": "⚖️ मिश्र",
              "not_mentioned": "➖ उल्लेख नाही", "unclear": "⚠️ अस्पष्ट"},
    "हिन्दी": {"supports": "✅ सहमत", "contradicts": "❌ असहमत", "mixed": "⚖️ मिश्रित",
              "not_mentioned": "➖ उल्लेख नहीं", "unclear": "⚠️ अस्पष्ट"},
}

def render_claim_table(store, files, language, threshold):
    st.caption("Type one statement. See which of your papers agree, disagree, or do not mention it.")
    if not files:
        st.info("Upload and index papers first.")
        return
    claim = st.text_area("Claim / विधान", key="ct_claim",
                         placeholder="e.g. MQTT is better than HTTP for constrained IoT devices.")
    chosen = st.multiselect("Papers to check", files, default=files[:12], max_selections=12, key="ct_papers")
    if st.button("Build claim table", disabled=not (claim.strip() and chosen)):
        with st.spinner("Reading each paper..."):
            try:
                st.session_state.claim_table = {"claim": claim.strip(),
                    "result": claim_table(store, claim.strip(), chosen, language, 3, threshold)}
            except Exception as e:
                st.error(str(e))
    res = st.session_state.get("claim_table")
    if not res: return
    labels = STANCE_LABEL.get(language, STANCE_LABEL["English"])
    rows, counts = res["result"]["rows"], res["result"]["counts"]
    st.markdown(f"**Claim:** {res['claim']}")
    c = st.columns(4)
    c[0].metric("Agree", counts.get("supports", 0))
    c[1].metric("Disagree", counts.get("contradicts", 0))
    c[2].metric("Mixed", counts.get("mixed", 0))
    c[3].metric("Not mentioned", counts.get("not_mentioned", 0))
    df = pd.DataFrame([{"Paper": r["paper"], "Result": labels.get(r["stance"], r["stance"]),
                        "Confidence %": r["confidence"], "Page": r["page"], "Why": r["note"]} for r in rows])
    st.dataframe(df)
    for r in rows:
        if r["evidence"]:
            with st.expander(f'{labels.get(r["stance"], r["stance"])}  {r["paper"]}, page {r["page"]}'):
                st.write(r["note"])
                st.caption(r["evidence"][:600])
    st.download_button("Download table (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                       "claim_table.csv", "text/csv")

def render_novelty(store, language):
    st.subheader("Novelty check")
    st.caption("Describe your research idea. The app searches arXiv and your own papers for similar work. "
               "It cannot prove that nothing exists: it only covers arXiv (mostly science and computing) and your library.")
    idea = st.text_area("Your idea / तुमची कल्पना", key="nov_idea", height=120,
                        placeholder="e.g. A Marathi question answering system for IoT study material with page-level citations")
    if st.button("Check novelty", disabled=not idea.strip()):
        with st.spinner("Searching arXiv and your library (about 20 seconds)..."):
            try:
                st.session_state.novelty = novelty_check(store, idea.strip(), language)
            except Exception as e:
                st.error(str(e))
    res = st.session_state.get("novelty")
    if not res: return
    box = {"Likely novel": st.success, "Partly explored": st.warning,
           "Already well explored": st.error}.get(res["verdict"], st.info)
    box(f'Verdict: {res["verdict"]}')
    st.markdown(res["report"])
    for n in res["notes"]: st.caption(n)
    if res["arxiv"]:
        st.markdown("**Closest arXiv papers**")
        for i, p in enumerate(res["arxiv"], 1):
            st.markdown(f'[A{i}] [{p["title"]}](https://arxiv.org/abs/{p["arxiv_id"]}) ({p["date"][:4]})')
    if res["library"]:
        st.markdown("**From your library**")
        for i, r in enumerate(res["library"], 1):
            st.markdown(f'[L{i}] {r["source"]}, page {r["page"]}')

def render_lit_review(store, files, language):
    st.subheader("Literature review")
    st.caption("Drafts a short literature review from the papers you choose, with a list of source passages. "
               "Always read and edit it before using it in your own report.")
    if not files:
        st.info("Upload and index papers first.")
        return
    chosen = st.multiselect("Papers to include", files, default=files[:6], max_selections=8, key="lr_papers")
    if st.button("Write literature review", disabled=not chosen):
        with st.spinner("Writing the review (about 30 seconds)..."):
            try:
                st.session_state.lit_review = literature_review(store, chosen, language)["report"]
            except Exception as e:
                st.error(str(e))
    report = st.session_state.get("lit_review")
    if report:
        st.markdown(report)
        st.download_button("Download review (Markdown)", report.encode("utf-8"),
                           "literature_review.md", "text/markdown")