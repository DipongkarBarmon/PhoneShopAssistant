import time

from google.genai import errors, types

from hybrid_demo import CHUNKS, client, vector_ranking

MODEL = "gemini-3.5-flash-lite"

REWRITE_CONFIG = types.GenerateContentConfig(
    temperature=0,                                   # same input -> same output
    system_instruction=(
        "You rewrite a customer's message as one short, clear English search query "
        "for a phone shop policy database (returns, refunds, warranty, payment, "
        "delivery, coupons, phone models, support hours). "
        "The message may be English, Bangla, or Banglish (Bangla written in English letters). "
        "Translate if needed. Fix spelling. "
        "Keep the same meaning. Do NOT add any detail the customer did not say. "
        "Output ONLY the query, nothing else."
    ),
)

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
    ("amar fone venge gese, ki korbo?", "RETURN:"),
    ("delivery te koto din lage Chattogram e?", "DELIVERY:"),
]


def rewrite(question):
    """Ask the AI for a clean search query. Wait once if we hit the rate limit (429)."""
    for attempt in range(2):
        try:
            response = client.models.generate_content(
                model=MODEL, contents=question, config=REWRITE_CONFIG
            )
            return response.text.strip()
        except errors.ClientError as e:
            if e.code == 429 and attempt == 0:
                print("   (429: waiting 30 seconds)")
                time.sleep(30)
                continue
            raise


def chunk_id(label):
    for i, chunk in enumerate(CHUNKS):
        if chunk.startswith(label):
            return i
    raise ValueError(f"No chunk starts with {label}")


def position(ranking, correct_id):
    return ranking.index(correct_id) + 1 if correct_id in ranking else None


stats = {"plain": {"hit1": 0, "hit3": 0}, "rewrite": {"hit1": 0, "hit3": 0}}

print(f"{'QUESTION':44} {'PLAIN':>5} {'REWR':>5}   REWRITTEN QUERY")
for question, label in TESTS:
    correct = chunk_id(label)
    rewritten = rewrite(question)
    results = {
        "plain": position(vector_ranking(question), correct),
        "rewrite": position(vector_ranking(rewritten), correct),
    }
    for name, pos in results.items():
        if pos == 1:
            stats[name]["hit1"] += 1
        if pos is not None and pos <= 3:
            stats[name]["hit3"] += 1
    print(f"{question[:44]:44} {str(results['plain']):>5} {str(results['rewrite']):>5}   {rewritten[:60]}")
    time.sleep(6)                                    # about 10 requests per minute: safe for the free tier

print(f"\nSUMMARY (out of {len(TESTS)} questions)")
for name, s in stats.items():
    print(f"  {name:8} hit@1 = {s['hit1']:2}   hit@3 = {s['hit3']:2}")