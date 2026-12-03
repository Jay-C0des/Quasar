import os
import json
import numpy as np

print("=== Detailed ChromaDB investigation ===")
try:
    import chromadb
    client = chromadb.PersistentClient(path="./chroma_db")
    
    col = client.get_collection("course_docs")
    count = col.count()
    print(f"  Record count: {count}")
    
    # Get all data
    all_data = col.get(limit=count)
    print(f"  Sample IDs (first 5): {all_data.get('ids', [])[:5]}")
    print(f"  Sample metadatas (first 5): {all_data.get('metadatas', [])[:5]}")
    
    # Analyze sources
    metadatas = all_data.get('metadatas', [])
    sources = {}
    for m in metadatas:
        src = m.get('source', 'unknown')
        sources[src] = sources.get(src, 0) + 1
    print(f"  Source distribution: {sources}")
    
    # Get unique sources
    print(f"  Unique sources: {list(sources.keys())}")
    
except Exception as e:
    print(f"Error: {e}")

print()
print("=== Git history ===")
import subprocess
result = subprocess.run(
    ['git', 'log', '--all', '--', 'index/meta.json', 'index/embeddings.npy', 'index/manifest.json', '--oneline'],
    capture_output=True, text=True, cwd=r'D:\Development\GEMINI_API'
)
print(f"stdout: {result.stdout}")
print(f"stderr: {result.stderr}")

print()
print("=== Check step2_chunk.py ===")
with open('step2_chunk.py', 'r') as f:
    content = f.read()
    # Look for key functions
    for line in content.split('\n'):
        if any(kw in line.lower() for kw in ['chunk', 'pdf', 'extract', 'pymupdf']):
            print(f"  {line.strip()}")