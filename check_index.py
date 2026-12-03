import json

with open('index/meta.json', 'r') as f:
    meta = json.load(f)
print('meta.json:')
print(f'  Number of chunks: {len(meta)}')
sources = set(m.get('source', 'unknown') for m in meta)
print(f'  Sources: {sources}')
for i, m in enumerate(meta[:3]):
    print(f'  Entry {i}: source={m.get("source")}, page={m.get("page")}, text_len={len(m.get("text", ""))}')

print()

with open('index/manifest.json', 'r') as f:
    manifest = json.load(f)
print('manifest.json:')
print(f'  embed_model: {manifest.get("embed_model")}')
print(f'  chunks: {manifest.get("chunks")}')
print(f'  dimensions: {manifest.get("dimensions")}')
print(f'  sources: {manifest.get("sources")}')