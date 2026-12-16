import pandas as pd
import streamlit as st
from src.evaluation import generate_test_set, run_evaluation, summarize

def render_eval(store, files, k, threshold):
    st.subheader("Evaluation")
    st.caption("Measures how accurate the system is. Questions are written by AI from your own papers, "
               "so treat the numbers as an estimate and keep the same papers when comparing changes.")
    if not files:
        st.info("Upload and index papers first.")
        return
    chosen = st.multiselect("Papers to test on", files, default=files[:3])
    c1, c2 = st.columns(2)
    n = c1.slider("Number of test questions", 5, 30, 10)
    qlang = c2.radio("Question language", ["English", "मराठी", "हिन्दी"], horizontal=True)
    judge = st.checkbox("Also test answer quality and refusal of unrelated questions (uses many more AI calls)")
    if st.button("Run evaluation", disabled=not chosen):
        try:
            with st.spinner("Writing test questions..."):
                items = generate_test_set(store, chosen, n, qlang)
            bar = st.progress(0)
            rows, oos = run_evaluation(store, items, k, threshold, judge, qlang,
                                       lambda d, t: bar.progress(int(100 * d / t)))
            bar.progress(100)
            st.session_state.eval = {"rows": rows, "oos": oos, "summary": summarize(rows, oos)}
        except Exception as e:
            st.error(str(e))
    res = st.session_state.get("eval")
    if not res: return
    s = res["summary"]
    st.markdown(f"### Results on {s['questions']} questions")
    st.markdown("**Did the system find the right page?** (higher is better)")
    m1, m2, m3 = st.columns(3)
    m1.metric("Hit@1 (hybrid)", f"{s['hybrid_hit1']:.0%}", f"{(s['hybrid_hit1'] - s['dense_hit1']) * 100:+.0f} pts vs plain")
    m2.metric("Hit@5 (hybrid)", f"{s['hybrid_hit5']:.0%}", f"{(s['hybrid_hit5'] - s['dense_hit5']) * 100:+.0f} pts vs plain")
    m3.metric("MRR (hybrid)", f"{s['hybrid_mrr']:.2f}", f"{s['hybrid_mrr'] - s['dense_mrr']:+.2f} vs plain")
    chart = pd.DataFrame({"Plain embedding search": [s["dense_hit1"], s["dense_hit5"], s["dense_mrr"]],
                          "Hybrid (improved)": [s["hybrid_hit1"], s["hybrid_hit5"], s["hybrid_mrr"]]},
                         index=["Hit@1", "Hit@5", "MRR"])
    st.bar_chart(chart)
    if "answer_correctness" in s:
        st.markdown("**Answer quality**")
        a1, a2, a3 = st.columns(3)
        a1.metric("Answer correctness", f"{s['answer_correctness']:.0%}")
        if "faithfulness" in s: a2.metric("Faithfulness (no made-up facts)", f"{s['faithfulness']:.0%}")
        if "refusal_rate" in s: a3.metric("Refuses unrelated questions", f"{s['refusal_rate']:.0%}")
    st.caption("Hit@k = the correct page was in the top k results. MRR = average of 1/rank of the correct page. "
               "If hybrid is not better than plain search on your papers, that is also a valid finding.")
    df = pd.DataFrame(res["rows"])
    with st.expander("See every test question"):
        st.dataframe(df)
    st.download_button("Download results (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                       "evaluation_results.csv", "text/csv")