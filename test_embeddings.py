import os
import math
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBED_MODEL = "gemini-embedding-001"

def embed(text):
    result = client.models.embed_content(model=EMBED_MODEL, contents=text)
    return result.embeddings[0].values

def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)

if __name__ == "__main__":
    # Check 1: how long is one vector?
    v = embed("A semiconductor has a band gap between 0.1 and 3 eV.")
    print("Vector length:", len(v))
    print("First 5 numbers:", [round(x, 4) for x in v[:5]])

    # Check 2: similar meaning vs unrelated meaning
    q = embed("What is the energy gap in a semiconductor?")
    similar = embed("Semiconductors have a forbidden energy gap between valence and conduction bands.")
    unrelated = embed("The recipe needs two cups of flour and an egg.")

    print("\nSimilar sentence score:  ", round(cosine_similarity(q, similar), 4))
    print("Unrelated sentence score:", round(cosine_similarity(q, unrelated), 4))