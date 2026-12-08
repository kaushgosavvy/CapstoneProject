import pandas as pd

tickets = pd.read_csv("data/tickets.csv")
eval_tickets = tickets.sample(100, random_state=42)
eval_texts = set(eval_tickets["text"])

unused = tickets[~tickets["text"].isin(eval_texts)]
few_shot_examples = (
    unused.drop_duplicates(subset=["category", "text"])
    .groupby("category", as_index=False)
    .first()
)
print(few_shot_examples)
for txt in few_shot_examples["text"]:
    assert txt not in eval_texts, f"Leakage into eval_tickets: {txt}"

for _, row in few_shot_examples.iterrows():
    print(f'Ticket: {row["text"]}\nJSON: {{"category": "{row["category"]}"}}\n')



import json
import pandas as pd
from app.support import (
    retrieve_bm25,
    retrieve_dense,
    retrieve_hybrid,
    retrieve_rerank,
)

with open("data/golden_set.json", "r", encoding="utf-8") as f:
    golden = json.load(f)
with open("data/oos_questions.json", "r", encoding="utf-8") as f:
    oos = json.load(f)

retrievers = {
    "Dense": retrieve_dense,
    "BM25": retrieve_bm25,
    "Hybrid_RRF": retrieve_hybrid,
    "Hybrid_Rerank": retrieve_rerank,
}

rank_rows = []
for g in golden:
    q, exp_id = g["question"], g["expected_doc_id"]
    row = {"question": q, "expected_doc_id": exp_id}
    for r_name, r_fn in retrievers.items():
        hits = [did for did, _, _ in r_fn(q, top_k=10)]
        row[r_name] = hits.index(exp_id) + 1 if exp_id in hits else "miss"
    rank_rows.append(row)

rank_df = pd.DataFrame(rank_rows)
print("Task 3 Retriever Ranks (16 Golden Questions):")
print(rank_df.to_string(index=False))

metric_rows = []
for r_name in retrievers:
    ranks = rank_df[r_name].tolist()
    hit3 = sum(1 for rk in ranks if rk != "miss" and rk <= 3) / len(ranks)
    mrr = sum((1.0 / rk) if rk != "miss" else 0.0 for rk in ranks) / len(ranks)
    metric_rows.append({"Retriever": r_name, "Hit@3": hit3, "MRR": mrr})
ret_metrics_df = pd.DataFrame(metric_rows)
print("\nTask 3 Hit@3 and MRR:")
print(ret_metrics_df.to_string(index=False))

# --- Task 4.2: Threshold Sweep (using top dense cosine similarity) ---
golden_sims = [retrieve_dense(g["question"], top_k=1)[0][2] for g in golden]
oos_sims = [retrieve_dense(o["question"], top_k=1)[0][2] for o in oos]

sweep_rows = []
for thresh in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    g_ans = sum(1 for s in golden_sims if s >= thresh)
    o_ref = sum(1 for s in oos_sims if s < thresh)
    sweep_rows.append({
        "threshold": thresh,
        "golden_answered_share": g_ans / len(golden),
        "oos_refused_share": o_ref / len(oos),
        "combined_rate": (g_ans + o_ref) / 24.0,
    })

sweep_df = pd.DataFrame(sweep_rows)
# Highest combined_rate; on ties choose lower threshold
best_thresh_row = sweep_df.sort_values(by=["combined_rate", "threshold"], ascending=[False, True]).iloc[0]
BEST_SIM_THRESHOLD = float(best_thresh_row["threshold"])
print("\nTask 4 Threshold Sweep:")
print(sweep_df.to_string(index=False))
print(f"Chosen threshold: {BEST_SIM_THRESHOLD:.2f}")