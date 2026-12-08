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