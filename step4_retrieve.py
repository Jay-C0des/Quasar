import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
import chromadb

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBED_MODEL = "gemini-embedding-001"
TOP_K = 5

db = chromadb.PersistentClient(path="chroma_db")
collection = db.get_collection(name="course_docs")

def embed_query(text):
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(http_options=types.HttpOptions(timeout=20000)),
    )
    return result.embeddings[0].values

def retrieve(question, k=TOP_K):
    query_vector = embed_query(question)
    results = collection.query(query_embeddings=[query_vector], n_results=k)
    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "score": round(1 - dist, 4),  # cosine distance -> similarity
        })
    return hits

if __name__ == "__main__":
    question = input("Ask a question about Unit 1: ")
    for i, h in enumerate(retrieve(question), start=1):
        print(f"\n--- Result {i} | page {h['page']} | score {h['score']} ---")
        print(h["text"][:300], "...")