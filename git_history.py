import subprocess
import json

# Show HEAD version of meta.json
result = subprocess.run(
    ['git', 'show', 'HEAD:index/meta.json'],
    capture_output=True, text=False, cwd=r'D:\Development\GEMINI_API'
)
if result.stdout:
    try:
        data = json.loads(result.stdout)
        print(f"HEAD meta.json chunks: {len(data)}")
        sources = set(m.get('source') for m in data)
        print(f"HEAD meta.json sources: {sources}")
    except Exception as e:
        print(f"HEAD meta.json parse error: {e}")
        print(f"stdout first 200: {result.stdout[:200]}")
else:
    print(f"Error: {result.stderr}")

# Show a specific commit's meta.json
print()
result2 = subprocess.run(
    ['git', 'show', 'f38e323:index/meta.json'],
    capture_output=True, text=False, cwd=r'D:\Development\GEMINI_API'
)
if result2.stdout:
    try:
        data2 = json.loads(result2.stdout)
        print(f"f38e323 meta.json chunks: {len(data2)}")
        sources2 = set(m.get('source') for m in data2)
        print(f"f38e323 meta.json sources: {sources2}")
    except Exception as e:
        print(f"f38e323 parse error: {e}")
        print(f"stdout first 200: {result2.stdout[:200]}")
else:
    print(f"Error: {result2.stderr}")

# Show another commit
print()
result3 = subprocess.run(
    ['git', 'show', '0776896:index/meta.json'],
    capture_output=True, text=False, cwd=r'D:\Development\GEMINI_API'
)
if result3.stdout:
    try:
        data3 = json.loads(result3.stdout)
        print(f"0776896 meta.json chunks: {len(data3)}")
        sources3 = set(m.get('source') for m in data3)
        print(f"0776896 meta.json sources: {sources3}")
    except Exception as e:
        print(f"0776896 parse error: {e}")
        print(f"stdout first 200: {result3.stdout[:200]}")
else:
    print(f"Error: {result3.stderr}")