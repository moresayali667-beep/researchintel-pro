import streamlit as st
from src.litreview import literature_review

def render_litreview(store, files, language):
    st.subheader("Literature review draft")
    st.caption("Papers निवडा आणि topic लिहा. App citations सह review बनवेल.")
    if not files:
        st.info("आधी papers upload आणि index करा.")
        return
    selected = st.multiselect("Choose papers", files, default=files[:4], max_selections=8)
    topic = st.text_input("Topic", placeholder="e.g. IoT security challenges")
    if st.button("Generate review", disabled=not (selected and topic.strip())):
        with st.spinner("Writing review..."):
            try:
                res = literature_review(store, topic.strip(), selected, language)
                st.session_state.litreview = (topic.strip(), res)
            except Exception as e:
                st.error(str(e))
    saved = st.session_state.get("litreview")
    if saved:
        topic, res = saved
        st.markdown(res["review"])
        st.markdown("**References**")
        for r in res["references"]:
            st.write(r)
        full = f"# {topic}\n\n{res['review']}\n\n## References\n" + "\n".join(res["references"])
        st.download_button("Download (.md)", full, file_name="literature_review.md")