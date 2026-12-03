import subprocess
import json

# Save git show output to a file in binary mode
result = subprocess.run(
    ['git', 'show', 'HEAD:index/meta.json'],
    capture_output=True, cwd=r'D:\Development\GEMINI_API'
)
with open('/tmp/meta_from_git.bin', 'wb') as f:
    f.write(result.stdout)

# Now read it back with proper encoding
with open('/tmp/meta_from_git.bin', 'rb') as f:
    raw = f.read()
print(f"File size: {len(raw)} bytes")
print(f"First 100 bytes: {raw[:100]}")

# Try decoding
for enc in ['utf-8', 'cp1252', 'latin-1', 'utf-16']:
    try:
        text = raw.decode(enc)
        data = json.loads(text)
        print(f"Success with {enc}: {len(data)} chunks")
        print(f"Sources: {set(m.get('source') for m in data)}")
        # Save the restored file
        with open('index/meta.json', 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)
        print(f"Written to index/meta.json")
        break
    except Exception as e:
        print(f"Failed with {enc}: {e}")