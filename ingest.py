import os
import glob
import time
from dotenv import load_dotenv
from google import genai
import chromadb
from step2_chunk import load_pdf, chunk_pages

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBED_MODEL = "gemini-embedding-001"
BATCH_SIZE = 10
DATA_DIR = "data"

def embed_batch(texts):
    result = client.models.embed_content(model=EMBED_MODEL, contents=texts)
    return [e.values for e in result.embeddings]

db = chromadb.PersistentClient(path="chroma_db")
collection = db.get_or_create_collection(
    name="course_docs",
    metadata={"hnsw:space": "cosine"},
)

pdf_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.pdf")))
print("PDFs found:", [os.path.basename(p) for p in pdf_files])

existing = set(collection.get()["ids"])

for path in pdf_files:
    source = os.path.basename(path)
    pages = load_pdf(path)
    chunks = chunk_pages(pages, source=source)
    print(f"\n{source}: {len(pages)} pages with text, {len(chunks)} chunks")

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        ids = [f"{c['source']}-p{c['page']}-{start + i}" for i, c in enumerate(batch)]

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
        existing.update(ids[i] for i in keep)
        print(f"  indexed chunks {start} to {start + len(batch) - 1}")
        time.sleep(7)

print("\nTotal stored:", collection.count())