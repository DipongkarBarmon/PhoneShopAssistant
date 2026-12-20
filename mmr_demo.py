from pathlib import Path

from dotenv import load_dotenv
from google import genai

from vector_store import VectorStore

load_dotenv()
client = genai.Client()
EMBEDDING_MODEL = "gemini-embedding-001"

text = (Path(__file__).parent / "faq_demo.txt").read_text(encoding="utf-8")
chunks = [p.strip() for p in text.split("\n\n") if p.strip()]

result = client.models.embed_content(model=EMBEDDING_MODEL, contents=chunks)
store = VectorStore()
store.add(chunks, [e.values for e in result.embeddings])

question = "What happens if I return a defective phone?"
q = client.models.embed_content(model=EMBEDDING_MODEL, contents=[question]).embeddings[0].values

print("NORMAL top 3")
for score, chunk, meta in store.search(q, k=3):
    print(f"  {score:.2f}  {chunk[:75]}")

print("\nMMR top 3")
for score, chunk, meta in store.search_mmr(q, k=3, fetch_k=6, lambda_mult=0.5):
    print(f"  {score:.2f}  {chunk[:75]}")