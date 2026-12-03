import os, sys, json
from unittest.mock import patch

os.chdir(r'D:\Development\GEMINI_API')

from step4_retrieve import _load_index, _lexical_index
import step4_retrieve as sr

print('=== 1. _load_index() verification ===')

# Normal load
vecs, meta = _load_index()
print(f'  Normal load: vecs shape={vecs.shape if vecs else None}, meta length={len(meta)}')

# Test missing meta
sr._state = {}
with patch('step4_retrieve.open', side_effect=FileNotFoundError()):
    vecs, meta = _load_index()
    print(f'  Missing meta: vecs={(vecs is not None)}, meta={meta}')

# Test corrupt JSON
sr._state = {}
with patch('step4_retrieve.open', side_effect=json.JSONDecodeError('bad', 'bad', 1)):
    vecs, meta = _load_index()
    print(f'  Corrupt meta: vecs={(vecs is not None)}, meta={meta}')

# Lexical fallback
lexical = _lexical_index()
print(f'  Lexical index available: {lexical is not None}')
if lexical:
    terms = __import__('step4_retrieve')._query_terms('quantum bit')
    scores = _lexical_scores(terms)
    print(f'  Lexical scores count: {len(scores)}')

print()
print('=== 2. list_sources() verification ===')
from step4_retrieve import list_sources
sources = list_sources()
print(f'  Sources: {sources}')
print(f'  Expected 6 sources: {len(sources) == 6}')

print()
print('=== 3. /healthz endpoint verification ===')
from app import app
with app.test_client() as client:
    resp = client.get('/healthz')
    data = resp.get_json()
    print(f'  Status code: {resp.status_code}')
    print(f'  text_index: {data["text_index"]}')
    print(f'  text_chunks: {data["text_chunks"]}')
    print(f'  embedding model: {data["embedding"]["model"]}')
    print(f'  embedding dimensions: {data["embedding"]["dimensions"]}')
    print(f'  visual_index: {data["visual_index"]}')
    print(f'  visual_diagram_count: {data["visual_diagram_count"]}')

print()
print('=== 4. Git tracking status ===')
import subprocess

result = subprocess.run(['git', 'ls-files', 'index/'], capture_output=True, text=True, cwd=r'D:\Development\GEMINI_API')
print(f'  index/ tracked files: {result.stdout.strip()}')

result = subprocess.run(['git', 'ls-files', 'visual_index/'], capture_output=True, text=True, cwd=r'D:\Development\GEMINI_API')
lines = result.stdout.strip().split(chr(10)) if result.stdout.strip() else []
count = len([l for l in lines if l])
print(f'  visual_index/ tracked files count: {count}')

print()
print('=== ALL VERIFICATIONS COMPLETE ===')