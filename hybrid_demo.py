import math
import re
from collections import Counter

import numpy as np
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()
EMBEDDING_MODEL = "gemini-embedding-001"

CHUNKS = [
    "RETURN: A defective phone can be returned within 7 days after delivery.",
    "REFUND: Refunds are paid within 5 to 7 working days to the original payment method.",
    "WARRANTY: Samsung and Xiaomi phones have a 12 month official warranty for manufacturing defects.",
    "COUPON: Use code EID10 for 10 percent off during Eid. Code WELCOME5 gives 5 percent off for new customers.",
    "DELIVERY: Dhaka delivery takes 1 day and costs 60 Taka. Other cities take 2 to 5 days.",
    "PAYMENT: We accept bKash, Nagad, cards and cash on delivery in Dhaka only.",
    "SUPPORT: Our support team is available from 10 AM to 8 PM, Saturday to Thursday.",
        "COUPON EID15: Code EID15 gives 15 percent off on orders above 50000 Taka.",
    "COUPON EID20: Code EID20 gives 20 percent off for students only.",
    "MODEL SM-A55: The Samsung SM-A55 phone has 8 GB RAM and 128 GB storage.",
    "MODEL SM-A35: The Samsung SM-A35 phone has 6 GB RAM and 128 GB storage.",
]


# ---------- 1. keyword search (BM25) ----------
def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())          # lowercase words and numbers


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tokens = [tokenize(d) for d in docs]
        self.N = len(docs)
        self.avgdl = sum(len(t) for t in self.tokens) / self.N
        self.df = Counter()                                  # in how many chunks does a word appear?
        for t in self.tokens:
            for w in set(t):
                self.df[w] += 1

    def idf(self, w):
        n = self.df.get(w, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def scores(self, query):
        out = []
        for toks in self.tokens:
            tf = Counter(toks)
            dl = len(toks)
            s = 0.0
            for w in tokenize(query):
                if w not in tf:
                    continue
                f = tf[w]
                s += self.idf(w) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out


# ---------- 2. vector search ----------
def embed(texts):
    result = client.models.embed_content(model=EMBEDDING_MODEL, contents=texts)
    vectors = np.array([e.values for e in result.embeddings], dtype=float)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


CHUNK_VECTORS = embed(CHUNKS)
BM25_INDEX = BM25(CHUNKS)


def vector_ranking(query):
    q = embed([query])[0]
    scores = CHUNK_VECTORS @ q
    return [int(i) for i in np.argsort(scores)[::-1]]


def keyword_ranking(query):
    scores = BM25_INDEX.scores(query)
    order = np.argsort(scores)[::-1]
    return [int(i) for i in order if scores[i] > 0]          # skip chunks with no matching word


# ---------- 3. merge with RRF ----------
def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:                                 # each ranking: chunk ids, best first
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def show(title, ranking, top=3):
    print(f"  {title}")
    if not ranking:
        print("     (nothing found)")
    for rank, i in enumerate(ranking[:top], start=1):
        print(f"     {rank}. {CHUNKS[i][:62]}")


if __name__ == "__main__":                                   # ✏️ CHANGED: runs only when you run this file
    for query in ["EID20", "SM-A35 RAM", "How much RAM does the SM-A55 have?"]:
        print(f"\nQUESTION: {query}")
        v = vector_ranking(query)
        kw = keyword_ranking(query)
        show("VECTOR", v)
        show("KEYWORD", kw)
        show("HYBRID (RRF)", rrf([v, kw]))