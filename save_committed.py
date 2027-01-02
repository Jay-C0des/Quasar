import subprocess, sys
result = subprocess.run(
    ['git', 'show', '55221b4:app.py'],
    capture_output=True, text=True, cwd='D:\\Quasar'
)
with open('D:/tmp/committed_app.py', 'w', encoding='utf-8') as f:
    f.write(result.stdout)
print('Saved committed app.py, length:', len(result.stdout))