import os
import json
import numpy as np

print("=== ChromaDB investigation ===")
try:
    import chromadb
    client = chromadb.PersistentClient(path="./chroma_db")
    print(f"ChromaDB client created at ./chroma_db")
    
    # List collections
    collections = client.list_collections()
    print(f"Collections: {[c.name for c in collections]}")
    
    for col in collections:
        if "course" in col.name.lower() or "docs" in col.name.lower() or "index" in col.name.lower():
            print(f"\n=== Collection: {col.name} ===")
            # Get collection
            col_obj = client.get_collection(col.name)
            print(f"  Record count: {col_obj.count()}")
            
            # Get all IDs
            all_ids = col_obj.get(ids=[f"id_{i}" for i in range(min(col_obj.count(), 10))])
            print(f"  Sample IDs: {all_ids.get('ids', [])[:5]}")
            
            # Get metadata
            all_data = col_obj.get(limit=min(col_obj.count(), 5))
            print(f"  Sample metadatas: {all_data.get('metadatas', [])}")
            
            # Get embeddings if available
            try:
                emb = col_obj.get_embeddings(limit=min(col_obj.count(), 3))
                print(f"  Sample embeddings: {emb[:3] if emb else 'None'}")
            except:
                print("  Embeddings not accessible via this method")
                
except ImportError:
    print("chromadb not available")
except Exception as e:
    print(f"Error: {e}")

print()
print("=== Git history for index files ===")
os.system('git log --all -- index/meta.json index/embeddings.npy index/manifest.json --oneline')