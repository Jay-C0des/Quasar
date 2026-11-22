import os
import time
from dotenv import load_dotenv
from google import genai
import chromadb
from step2_chunk import load_pdf, chunk_pages

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBED_MODEL = "gemini-embedding-001"
BATCH_SIZE = 10
PDF_PATH = "data/unit1_semiconductor.pdf"
SOURCE_NAME = "unit1_semiconductor.pdf"

def embed_batch(texts):
    result = client.models.embed_content(model=EMBED_MODEL, contents=texts)
    return [e.values for e in result.embeddings]

pages = load_pdf(PDF_PATH)
chunks = chunk_pages(pages, source=SOURCE_NAME)
print("Chunks to index:", len(chunks))

# Persistent database saved in ./chroma_db
db = chromadb.PersistentClient(path="chroma_db")
collection = db.get_or_create_collection(
    name="course_docs",
    metadata={"hnsw:space": "cosine"},
)

# Skip if already indexed, so re-running is safe
existing = set(collection.get()["ids"])

for start in range(0, len(chunks), BATCH_SIZE):
    batch = chunks[start:start + BATCH_SIZE]
    ids = [f"{c['source']}-p{c['page']}-{start + i}" for i, c in enumerate(batch)]

    # Only embed chunks not already stored
    keep = [i for i, cid in enumerate(ids) if cid not in existing]
    if not keep:
        continue

    texts = [batch[i]["text"] for i in keep]
    vectors = embed_batch(texts)

    collection.add(
        ids=[ids[i] for i in keep],
        embeddings=vectors,
        documents=texts,
        metadatas=[{"source": batch[i]["source"], "page": batch[i]["page"]} for i in keep],
    )
    print(f"Indexed chunks {start} to {start + len(batch) - 1}")
    time.sleep(1)  # be gentle with the free-tier rate limit

print("Total stored:", collection.count())