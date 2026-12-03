import os
os.chdir(r'D:\Development\GEMINI_API')

from app import app

with app.test_client() as client:
    # Test health endpoint
    resp = client.get('/healthz')
    data = resp.get_json()
    print('=== /healthz endpoint ===')
    print(f'Status code: {resp.status_code}')
    print(f'text_index: {data["text_index"]}')
    print(f'text_chunks: {data["text_chunks"]}')
    print(f'embedding model: {data["embedding"]["model"]}')
    print(f'embedding dimensions: {data["embedding"]["dimensions"]}')
    print(f'sources: {data["sources"]}')
    print(f'visual_index: {data["visual_index"]}')
    print(f'visual_diagram_count: {data["visual_diagram_count"]}')
    print(f'status: {data["status"]}')
    
    # Test sources endpoint
    print()
    print('=== /sources endpoint ===')
    resp2 = client.get('/sources')
    sources_data = resp2.get_json()
    print(f'Sources: {sources_data}')