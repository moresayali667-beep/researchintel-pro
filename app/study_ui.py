import streamlit as st
from src.study import make_flashcards, make_quiz, explain_simply, exam_questions

def _step(d, n):
    st.session_state.st_i = (st.session_state.get("st_i", 0) + d) % max(n, 1)

def render_study(store, files, language):
    st.caption("Turn a paper into flashcards, a quiz, a simple explanation or exam questions.")
    if not files:
        st.info("Upload and index papers first (Library).")
        return
    source = st.selectbox("Paper", files, key="st_paper")
    mode = st.radio("Study mode", ["Flashcards", "Quiz", "Explain simply", "Exam questions"],
                    horizontal=True, label_visibility="collapsed", key="st_mode")

    if mode == "Flashcards":
        n = st.slider("Number of cards", 5, 20, 10, key="st_n_cards")
        if st.button("Make flashcards", type="primary"):
            with st.spinner("Making flashcards..."):
                try:
                    cards = make_flashcards(store, source, n, language)
                    st.session_state.st_cards = cards; st.session_state.st_i = 0
                    if not cards: st.warning("Could not make cards. Try again.")
                except Exception as e: st.error(str(e))
        cards = st.session_state.get("st_cards") or []
        if cards:
            i = st.session_state.get("st_i", 0) % len(cards)
            c = cards[i]
            st.caption(f"Card {i + 1} of {len(cards)}")
            with st.container(border=True):
                st.markdown(f"### {c['q']}")
                if st.toggle("Show answer", key=f"sa_{i}"):
                    st.success(c["a"])
                    if c.get("page"): st.caption(f"Page {c['page']}")
            b1, b2 = st.columns(2)
            b1.button("◀ Previous", on_click=_step, args=(-1, len(cards)), use_container_width=True)
            b2.button("Next ▶", on_click=_step, args=(1, len(cards)), use_container_width=True)

    elif mode == "Quiz":
        n = st.slider("Number of questions", 3, 15, 5, key="st_n_quiz")
        if st.button("Make quiz", type="primary"):
            with st.spinner("Making quiz..."):
                try:
                    st.session_state.st_quiz = make_quiz(store, source, n, language)
                    st.session_state.st_done = False
                    for key in [k for k in st.session_state if str(k).startswith("qz_")]:
                        del st.session_state[key]
                    if not st.session_state.st_quiz: st.warning("Could not make a quiz. Try again.")
                except Exception as e: st.error(str(e))
        quiz = st.session_state.get("st_quiz") or []
        for i, q in enumerate(quiz):
            st.markdown(f"**Q{i + 1}. {q['q']}**")
            st.radio("Choose", q["options"], index=None, key=f"qz_{i}", label_visibility="collapsed")
        if quiz and st.button("Check answers"):
            st.session_state.st_done = True
        if quiz and st.session_state.get("st_done"):
            score = 0
            for i, q in enumerate(quiz):
                picked = st.session_state.get(f"qz_{i}")
                right = q["options"][q["answer"]]
                if picked == right:
                    score += 1; st.success(f"Q{i + 1}: correct")
                else:
                    st.error(f"Q{i + 1}: correct answer is {right}")
                if q.get("explanation"): st.caption(q["explanation"])
            st.metric("Score", f"{score} / {len(quiz)}")

    elif mode == "Explain simply":
        level = st.selectbox("Explain for", ["school student", "college student", "expert"], index=1)
        if st.button("Explain", type="primary"):
            with st.spinner("Writing explanation..."):
                try: st.session_state.st_explain = explain_simply(store, source, level, language)
                except Exception as e: st.error(str(e))
        text = st.session_state.get("st_explain")
        if text:
            st.markdown(text)
            st.download_button("Download (Markdown)", text.encode("utf-8"), "explanation.md", "text/markdown")

    else:
        n = st.slider("Number of questions", 3, 12, 6, key="st_n_exam")
        if st.button("Make exam questions", type="primary"):
            with st.spinner("Writing questions..."):
                try: st.session_state.st_exam = exam_questions(store, source, n, language)
                except Exception as e: st.error(str(e))
        text = st.session_state.get("st_exam")
        if text:
            st.markdown(text)
            st.download_button("Download (Markdown)", text.encode("utf-8"), "exam_questions.md", "text/markdown")