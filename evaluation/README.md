# Step 8 — Evaluation

1. Put the actual research papers used by the test set in `data/uploads/`.
2. Copy `testset.template.json` to `testset.json`.
3. Create 30–50 questions yourself: about 75% answerable and 25% unanswerable.
   For every answerable question, use the exact filename, a short exact evidence phrase,
   and a 1–2 sentence reference answer from the paper.
4. Run retrieval evaluation first (no LLM calls):

   `python evaluation/eval_retrieval.py`

5. Run answer evaluation second (uses your configured LLM and may incur API cost):

   `python evaluation/eval_answers.py`

Results are saved in `evaluation/results/`. Do not invent or manually fill metrics.
Review `answer_results.csv` manually and record the final run's actual results.
