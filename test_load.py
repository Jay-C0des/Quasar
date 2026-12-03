import step4_retrieve as sr

# Reset the module state
sr._state = {}
sr._lexical = {}

# Test _load_index
vecs, meta = sr._load_index()
print(f'vecs is None: {vecs is None}')
print(f'meta length: {len(meta) if meta else 0}')

# Print sources
sources = set()
if meta:
    for m in meta:
        sources.add(m.get('source'))
print(f'Sources: {sorted(sources)}')