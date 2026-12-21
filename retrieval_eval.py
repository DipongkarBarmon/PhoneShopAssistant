import time

from hybrid_demo import CHUNKS, keyword_ranking, rrf, vector_ranking

# (question, the label that the correct chunk starts with)
TESTS = [
    ("I want my money back", "REFUND:"),
    ("How many days do I have to return a broken phone?", "RETURN:"),
    ("Is there a guarantee on Xiaomi?", "WARRANTY:"),
    ("Can I pay by bKash?", "PAYMENT:"),
    ("Do you take cash when the courier arrives?", "PAYMENT:"),
    ("When is the support team open?", "SUPPORT:"),
    ("Is Friday a working day for your agents?", "SUPPORT:"),
    ("How much does delivery to Dhaka cost?", "DELIVERY:"),
    ("EID20", "COUPON EID20:"),
    ("Student discount code", "COUPON EID20:"),
    ("SM-A35 RAM", "MODEL SM-A35:"),
    ("How much storage does the SM-A55 have?", "MODEL SM-A55:"),
    ("আমি টাকা ফেরত চাই", "REFUND:"),
    ("ফোন ফেরত দিতে কয়দিন সময় পাব?", "RETURN:"),
    ("Taka ferot kivabe pabo?", "REFUND:"),
]


def chunk_id(label):
    for i, chunk in enumerate(CHUNKS):
        if chunk.startswith(label):
            return i
    raise ValueError(f"No chunk starts with {label}")


def position(ranking, correct_id):
    """1 = first place. None = not found at all."""
    return ranking.index(correct_id) + 1 if correct_id in ranking else None


stats = {name: {"hit1": 0, "hit3": 0} for name in ("vector", "keyword", "hybrid")}

print(f"{'QUESTION':52} {'VEC':>4} {'KEY':>4} {'HYB':>4}")
for question, label in TESTS:
    correct = chunk_id(label)
    v = vector_ranking(question)
    kw = keyword_ranking(question)
    rankings = {"vector": v, "keyword": kw, "hybrid": rrf([v, kw])}
    row = []
    for name, ranking in rankings.items():
        pos = position(ranking, correct)
        row.append("-" if pos is None else str(pos))
        if pos == 1:
            stats[name]["hit1"] += 1
        if pos is not None and pos <= 3:
            stats[name]["hit3"] += 1
    print(f"{question[:52]:52} {row[0]:>4} {row[1]:>4} {row[2]:>4}")
    time.sleep(2)                                            # be kind to the free quota

print(f"\nSUMMARY (out of {len(TESTS)} questions)")
for name, s in stats.items():
    print(f"  {name:8} hit@1 = {s['hit1']:2}   hit@3 = {s['hit3']:2}")